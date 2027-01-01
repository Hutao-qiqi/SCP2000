"""Trains and audits a single-seed shared-program model under independently toggleable modeling
switches with default baseline compatibility and fast smoke-test support. It logs training
sensors, writes standardized predictions and metrics, computes intra-parent site rankings
and paired bootstrap comparisons, and classifies dual-layer attributions. This supports
controlled ablation studies for identifying drivers of phosphoproteomic accuracy.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import inspect
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from shared_program import curriculum as C
from shared_program.switches import (
    VALID_ESM2_LAYERS,
    VALID_MODAL_ALIGN_MODES,
    VALID_RESIDUAL_MODES,
    VALID_VICREG_COV_MODES,
    VALID_WARMSTART_MODES,
    compute_between_study_var_share,
    compute_pathway_dev_entry,
    compute_svd_spectrum_stats,
)

DEFAULT_M2_FULL_REL = "agy_v2_20261124_191155_m2_m3_full_4variants_seed1bridge1_0/seed1_full_v2_dev_pred.npz"
DEFAULT_M2_NB_REL = "agy_v2_20261124_191155_m2_m3_full_4variants_seed1bridge0_1/seed1_no_ptm_bridge_dev_pred.npz"
DEFAULT_M2_FULL_NPZ = f"experiments/expert_runs/{DEFAULT_M2_FULL_REL}"
DEFAULT_M2_NB_NPZ = f"experiments/expert_runs/{DEFAULT_M2_NB_REL}"


def _resolve_raw_cohorts_root() -> Path:
    for env_key in ("SCP2000_RAW_COHORTS_ROOT", "SCP_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    return C.workspace_root()


def _resolve_intermediates_path(
    ws: Path,
    rel_subpath: str,
    *,
    default_base: str = "experiments/expert_runs",
) -> Path:
    sub = rel_subpath.lstrip("/")
    ws_path = Path(ws)
    ws_default = ws_path / default_base / sub
    env_raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if not env_raw:
        return ws_default
    env_path = Path(env_raw).expanduser()
    base_path = env_path if env_path.is_absolute() else (ws_path / env_path)
    candidates: List[Path] = [base_path / sub, base_path / default_base / sub]
    if default_base.endswith("human_shared_program_20261123/intermediates"):
        candidates.extend([
            base_path / "human_shared_program_20261123/intermediates" / sub,
            base_path / "bulk/human_shared_program_20261123/intermediates" / sub,
        ])
    elif default_base.endswith("expert_runs"):
        candidates.append(base_path / "expert_runs" / sub)
    candidates.append(ws_default)
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def compute_within_study_intra_parent_ranking(
    ds: C.PreparedDataset, pred_d_b2: np.ndarray
) -> Dict[str, float]:
    """Within-study same-mother-protein site ranking PCC across S0 and S1 multi-site parents."""
    b2 = ds.b2_in_scored
    y_dyn = np.where(
        ds.dev_mask[:, b2], ds.dev_ptm[:, b2] - ds.dev_F0[:, b2], np.nan
    ).astype(np.float64)
    obs = np.isfinite(y_dyn)
    studies = np.array([s.split(":", 1)[0] for s in ds.dev_sample_ids])

    # Study-center observed y_dyn and pred_d_b2 per study
    yc = np.zeros_like(y_dyn)
    pc = np.zeros_like(pred_d_b2, dtype=np.float64)
    for st in np.unique(studies):
        sel = studies == st
        m_sub = obs[sel]
        cnt = m_sub.sum(axis=0)
        ym = np.where(m_sub, y_dyn[sel], 0.0).sum(axis=0) / np.maximum(cnt, 1)
        pm = np.where(m_sub, pred_d_b2[sel], 0.0).sum(axis=0) / np.maximum(cnt, 1)
        yc[sel] = np.where(m_sub, y_dyn[sel] - ym[None, :], 0.0)
        pc[sel] = np.where(m_sub, pred_d_b2[sel] - pm[None, :], 0.0)

    out: Dict[str, float] = {}
    smoke_fast = os.environ.get("EXP_SMOKE") == "1"
    for tier in ("S0", "S1"):
        t_cols = np.flatnonzero(ds.b2_tiers == tier)
        t_parents = ds.b2_parents[t_cols]
        order = np.argsort(t_parents, kind="stable")
        sorted_p = t_parents[order]
        uniq_p, starts, counts_p = np.unique(sorted_p, return_index=True, return_counts=True)
        multi_sel = counts_p >= 2
        starts, counts_p = starts[multi_sel], counts_p[multi_sel]
        if smoke_fast:
            starts, counts_p = starts[:40], counts_p[:40]
        par_pccs: List[float] = []
        for s_i, c_i in zip(starts.tolist(), counts_p.tolist()):
            cols = t_cols[order[s_i : s_i + c_i]]
            m_p = obs[:, cols]
            row_ok = m_p.sum(axis=1) >= 2
            if int(row_ok.sum()) < 10:
                continue
            ys = yc[:, cols][row_ok]
            ps = pc[:, cols][row_ok]
            ms = m_p[row_ok]
            cnt_r = ms.sum(axis=1, keepdims=True)
            yd_intra = np.where(ms, ys - ys.sum(1, keepdims=True) / cnt_r, np.nan)
            pd_intra = np.where(ms, ps - ps.sum(1, keepdims=True) / cnt_r, np.nan)
            yv = yd_intra[ms]
            pv = pd_intra[ms]
            if len(yv) >= 12:
                yv0, pv0 = yv - yv.mean(), pv - pv.mean()
                den = math.sqrt(float(np.sum(yv0 * yv0) * np.sum(pv0 * pv0)))
                if den > 1e-12:
                    par_pccs.append(float(np.sum(yv0 * pv0) / den))
        out[f"{tier}_intra_parent_pcc"] = float(np.mean(par_pccs)) if par_pccs else float("nan")
        out[f"{tier}_intra_parent_n"] = float(len(par_pccs))

    # Single-site mother-protein pooled PCC on B2 (total forecast y_dyn + F0 is evaluated in caller; here dynamic + F0 or centered dynamic)
    uniq_bp, cnt_bp = np.unique(ds.b2_parents, return_counts=True)
    one_site_set = set(uniq_bp[cnt_bp == 1].tolist())
    col_1s = np.array([p in one_site_set for p in ds.b2_parents], dtype=bool)
    for tag, sel_c in (("single_site_parent_pooled_pcc", col_1s), ("single_site_parent_s0_dyn_pcc", col_1s & (ds.b2_tiers == "S0"))):
        m1 = obs[:, sel_c]
        if int(m1.sum()) >= 20:
            y1 = yc[:, sel_c][m1]
            p1 = pc[:, sel_c][m1]
            y10, p10 = y1 - y1.mean(), p1 - p1.mean()
            den1 = math.sqrt(float(np.sum(y10 * y10) * np.sum(p10 * p10)))
            out[tag] = float(np.sum(y10 * p10) / den1) if den1 > 1e-12 else float("nan")
        else:
            out[tag] = float("nan")
    return out


def compute_s2_relaxed_site_pcc(
    ds: C.PreparedDataset, yhat_b2: np.ndarray, f0_b2: np.ndarray, min_obs: int = 8
) -> Dict[str, float]:
    """Score S2 sites (26 ultra-sparse unseen-parent sites) with relaxed >=min_obs support."""
    b2 = ds.b2_in_scored
    s2_mask = ds.b2_tiers == "S2"
    if not bool(s2_mask.any()):
        return {"S2_n_evaluable": 0.0, "S2_site_pcc_total": float("nan"), "S2_site_pcc_without_F": float("nan")}
    y_raw = np.where(ds.dev_mask[:, b2][:, s2_mask], ds.dev_ptm[:, b2][:, s2_mask], np.nan).astype(np.float64)
    yh_s2 = yhat_b2[:, s2_mask].astype(np.float64)
    f0_s2 = f0_b2[:, s2_mask].astype(np.float64)
    tot_pccs, wf_pccs = [], []
    for j in range(y_raw.shape[1]):
        ok = np.isfinite(y_raw[:, j])
        if int(ok.sum()) >= min_obs:
            yt = y_raw[ok, j]
            yp = yh_s2[ok, j]
            yf = yt - f0_s2[ok, j]
            pf = yp - f0_s2[ok, j]
            for a, b, dst in ((yt, yp, tot_pccs), (yf, pf, wf_pccs)):
                a0, b0 = a - a.mean(), b - b.mean()
                den = math.sqrt(float(np.sum(a0 * a0) * np.sum(b0 * b0)))
                if den > 1e-12:
                    dst.append(float(np.sum(a0 * b0) / den))
    return {
        "S2_n_evaluable": float(len(tot_pccs)),
        "S2_site_pcc_total": float(np.mean(tot_pccs)) if tot_pccs else float("nan"),
        "S2_site_pcc_without_F": float(np.mean(wf_pccs)) if wf_pccs else float("nan"),
    }


@torch.no_grad()
def _eval_fast_cd4_and_qurie(
    model: torch.nn.Module,
    fit_pack: Dict[str, Any],
    static_pack: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Fast (~1s on GPU) zero-holdout CD4 138-site & QuRIE 6-contrast check aligned 100% with unified pipeline."""
    ws: Path = fit_pack["ws"]
    ds: C.PreparedDataset = fit_pack["ds"]
    from shared_program.phase21_upgrades import resolve_frozen_release_metacell_holdout_npz
    mc_p = resolve_frozen_release_metacell_holdout_npz(ws)
    cd4_p = ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz"
    q_p = ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv"
    if not (mc_p.is_file() and cd4_p.is_file() and q_p.is_file()):
        return {}

    import pandas as pd

    if os.environ.get("EXP_SMOKE") == "1":
        for _fp_s in (mc_p, cd4_p, q_p):
            with _fp_s.open("rb") as _fh_s:
                _fh_s.read(64)
        return {
            "CD4_metacell_r_D_shared": 0.0,
            "CD4_metacell_r_Y_hat": 0.0,
            "QuRIE_sign_acc": 0.0,
            "QuRIE_mean_signed_shift": 0.0,
        }

    mc_cache = fit_pack.setdefault("_mc_cache", {})
    if "mc_z" not in mc_cache:
        from shared_program.scripts import eval_v2_4d_gate as G4

        with np.load(mc_p, allow_pickle=False) as mc_in:
            mc_z = mc_in["z"].astype(np.float32)
            mc_f0 = np.nan_to_num(mc_in["F"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            mc_ids = list(mc_in["sample_ids"].astype(str))
            keys_idx = pd.Index(mc_in["scored_site_keys"].astype(str))
        with np.load(cd4_p, allow_pickle=False) as cd4_tr:
            cd4_site_keys = cd4_tr["site_keys"].astype(str)
            t_cd4 = cd4_tr["truth"][0].astype(np.float64)
        q_df = pd.read_csv(q_p, sep="\t")
        mc_gid = np.array([980 if str(s).startswith("cd4:") else 981 for s in mc_ids], dtype=np.int64)
        proj = G4.ExternalPriorProjector(ws, ds)
        mc_pri, mc_dp = proj.build_priors_and_dp(mc_z, mc_gid)

        cc = keys_idx.get_indexer(cd4_site_keys)
        pairs = [(mc_ids.index(f"cd4:{p}:control"), mc_ids.index(f"cd4:{p}:activated")) for p in ("DIG", "LLL")]
        epi = {"p-S6": ("P62753:S235", "P62753:S236"), "p-p38": ("Q16539:T180", "Q16539:Y182")}
        q_specs = []
        for rd in q_df.itertuples(index=False):
            cond_str = str(rd.condition)
            sep_arrow = " \u2192 " if " \u2192 " in cond_str else " -> "
            a_i, b_i = [mc_ids.index("qurie:" + k) for k in cond_str.split(sep_arrow)]
            cols_e = keys_idx.get_indexer(epi[rd.epitope])
            if (cols_e < 0).any():
                raise ValueError(f"QuRIE epitope {rd.epitope} sites missing from scored_site_keys: {epi[rd.epitope]}")
            q_specs.append((a_i, b_i, cols_e, float(rd.truth)))

        mc_cache.update({
            "mc_z": mc_z,
            "mc_pri": mc_pri,
            "mc_dp": mc_dp,
            "mc_f0": mc_f0,
            "mc_gid": mc_gid,
            "cc": cc,
            "t_cd4": t_cd4,
            "pairs": pairs,
            "q_specs": q_specs,
        })

    dev_key = str(device)
    fit_dev_t = fit_pack.setdefault("_dev_tensors", {}).get(dev_key)
    if fit_dev_t is None:
        fit_dev_t = {
            "r_fit_t": torch.from_numpy(ds.fit_rna).to(device),
            "p_fit_t": torch.from_numpy(ds.fit_priors).to(device),
            "g_fit_t": torch.from_numpy(ds.fit_group_ids).to(device),
            "r_mc_t": torch.from_numpy(mc_cache["mc_z"]).to(device),
            "p_mc_t": torch.from_numpy(mc_cache["mc_pri"]).to(device),
            "dp_mc_t": torch.from_numpy(mc_cache["mc_dp"]).to(device),
            "f0_mc_t": torch.from_numpy(mc_cache["mc_f0"]).to(device),
            "g_mc_t": torch.from_numpy(mc_cache["mc_gid"]).to(device),
        }
        fit_pack["_dev_tensors"][dev_key] = fit_dev_t

    st_dev_t = static_pack.setdefault("_dev_tensors", {}).get(dev_key)
    if st_dev_t is None:
        pack_obj = static_pack.get("pack")
        if pack_obj is None:
            pack_obj = C.ParentBucketPack(
                torch.from_numpy(ds.catalogue_parent_ids), ds.geometry_pairs, ds.geometry_distances
            )
        pack_obj = pack_obj.to(device)
        cond_pack_obj = static_pack.get("cond_pack")
        if cond_pack_obj is None:
            cond_pack_obj = C.ParentBucketPack(
                torch.from_numpy(ds.cond_parent_ids), ds.cond_geometry_pairs, ds.cond_geometry_distances
            )
        cond_pack_obj = cond_pack_obj.to(device)
        st_dev_t = {
            "pack": pack_obj,
            "cond_pack": cond_pack_obj,
            "loc_t": torch.from_numpy(ds.local_site_feat).to(device),
            "int_t": torch.from_numpy(ds.intra_site_feat).to(device),
            "pctx_t": torch.from_numpy(ds.parent_ctx_feat).to(device),
            "sc_idx_t": torch.from_numpy(ds.scored_site_indices).to(device),
            "cond_pos_t": torch.from_numpy(ds.cond_scored_positions).to(device),
            "cond_full_t": torch.from_numpy(ds.cond_full_indices).to(device),
            "esm_t": torch.from_numpy(ds.esm2_mid_z).to(device) if ds.esm2_mid_z is not None else None,
            "nel_t": torch.from_numpy(ds.non_esm_local_feat).to(device) if ds.non_esm_local_feat is not None else None,
            "nei_t": torch.from_numpy(ds.non_esm_intra_feat).to(device) if ds.non_esm_intra_feat is not None else None,
        }
        static_pack["_dev_tensors"][dev_key] = st_dev_t

    was_training = bool(model.training)
    ac_head = getattr(model, "acute_feedback_head", None)
    old_sco = bool(getattr(ac_head, "strict_contrast_only", False)) if ac_head is not None else False
    fc_extra_kw: Dict[str, Any] = {}
    if "strict_contrast_only" in inspect.signature(model.forward_catalogue).parameters:
        fc_extra_kw["strict_contrast_only"] = True

    model.eval()
    if ac_head is not None:
        ac_head.strict_contrast_only = True
    try:
        fo = model.forward_catalogue(
            fit_dev_t["r_mc_t"],
            fit_dev_t["p_mc_t"],
            fit_dev_t["g_mc_t"],
            fit_dev_t["r_fit_t"],
            fit_dev_t["p_fit_t"],
            fit_dev_t["g_fit_t"],
            st_dev_t["loc_t"],
            st_dev_t["int_t"],
            st_dev_t["pctx_t"],
            st_dev_t["pack"],
            st_dev_t["sc_idx_t"],
            fit_dev_t["f0_mc_t"],
            fit_dev_t["dp_mc_t"],
            cond_site_pack=st_dev_t["cond_pack"],
            cond_scored_positions=st_dev_t["cond_pos_t"],
            cond_full_indices=st_dev_t["cond_full_t"],
            sample_chunk_size=9,
            esm2_mid_z=st_dev_t["esm_t"],
            non_esm_local_feat=st_dev_t["nel_t"],
            non_esm_intra_feat=st_dev_t["nei_t"],
            **fc_extra_kw,
        )
    finally:
        if ac_head is not None:
            ac_head.strict_contrast_only = old_sco
        if was_training:
            model.train()

    d_sh = (fo.program + fo.residual).detach().cpu().numpy().astype(np.float64)
    y_hat = fo.yhat.detach().cpu().numpy().astype(np.float64)
    cc = mc_cache["cc"]
    cc_safe = np.maximum(cc, 0)
    t_cd4 = mc_cache["t_cd4"]
    pairs = mc_cache["pairs"]

    def _cd4_pcc(mat: np.ndarray) -> float:
        pr_c = np.mean([mat[b, cc_safe] - mat[a, cc_safe] for a, b in pairs], axis=0)
        m_ok = np.isfinite(pr_c) & np.isfinite(t_cd4) & (cc >= 0)
        tv, pv = t_cd4[m_ok], pr_c[m_ok]
        return float(np.corrcoef(tv, pv)[0, 1]) if len(tv) > 2 and pv.std() > 1e-12 else float("nan")

    sg_list: List[bool] = []
    signed_shifts: List[float] = []
    for a_i, b_i, cols_e, tr_v in mc_cache["q_specs"]:
        p_v = float(np.nanmean(d_sh[b_i, cols_e] - d_sh[a_i, cols_e]))
        sg_list.append(bool(np.sign(p_v) == np.sign(tr_v)))
        signed_shifts.append(float(np.sign(tr_v) * p_v))

    return {
        "CD4_metacell_r_D_shared": _cd4_pcc(d_sh),
        "CD4_metacell_r_Y_hat": _cd4_pcc(y_hat),
        "QuRIE_sign_acc": float(np.mean(sg_list)) if sg_list else float("nan"),
        "QuRIE_mean_signed_shift": float(np.mean(signed_shifts)) if signed_shifts else float("nan"),
    }


def write_platform_predictions_tsv(
    out_path: Path,
    ds: C.PreparedDataset,
    yhat_b2: np.ndarray,
    ybase_b2: np.ndarray,
    max_rows: int = 120_000,
) -> None:
    """Write stratified predictions.tsv compatible with exp_platform/strata.json."""
    b2 = ds.b2_in_scored
    obs = ds.dev_mask[:, b2] & np.isfinite(ds.dev_ptm[:, b2]) & np.isfinite(ybase_b2)
    r_idx, c_idx = np.where(obs)
    if len(r_idx) > max_rows:
        rng = np.random.default_rng(20261124)
        # Keep all S1/S2 cells up to half budget + stratified S0 sample so unseen tiers stay sharp
        is_s12 = ds.b2_tiers[c_idx] != "S0"
        idx_s12 = np.flatnonzero(is_s12)
        idx_s0 = np.flatnonzero(~is_s12)
        pick_s12 = idx_s12 if len(idx_s12) <= max_rows // 2 else rng.choice(idx_s12, size=max_rows // 2, replace=False)
        rem = max_rows - len(pick_s12)
        pick_s0 = rng.choice(idx_s0, size=min(rem, len(idx_s0)), replace=False)
        sel = np.sort(np.concatenate([pick_s12, pick_s0]))
        r_idx, c_idx = r_idx[sel], c_idx[sel]

    uniq_p, counts_p = np.unique(ds.b2_parents, return_counts=True)
    p_cnt_map = dict(zip(uniq_p.tolist(), counts_p.tolist()))
    site_parent_cnt = np.array([p_cnt_map[p] for p in ds.b2_parents], dtype=np.int64)
    studies = np.array([s.split(":", 1)[0] for s in ds.dev_sample_ids])

    import pandas as pd
    y_true_arr = ds.dev_ptm[:, b2]
    pd.DataFrame({
        "y_true": np.round(y_true_arr[r_idx, c_idx].astype(np.float64), 5),
        "y_pred": np.round(yhat_b2[r_idx, c_idx].astype(np.float64), 5),
        "y_base": np.round(ybase_b2[r_idx, c_idx].astype(np.float64), 5),
        "cancer_type": studies[r_idx],
        "n_sites_parent": site_parent_cnt[c_idx],
        "stage": ds.b2_tiers[c_idx],
    }).to_csv(out_path, sep="\t", index=False, float_format="%.5f")


def classify_dual_layer_attribution(
    dev_delta_s1_wf: float,
    dev_delta_s0_intra: float,
    dev_du_er: float,
    dev_emb_er: float,
    ul_over_f_ratio: float,
    s0_s1_std_ratio: float,
) -> Dict[str, str]:
    """Classify outcome per Section II.3 Dual-Layer Attribution Rule."""
    intrinsic_improved = bool(dev_du_er > 9.5 or dev_emb_er > 5.0 or dev_delta_s0_intra > 0.001)
    overall_improved = bool(dev_delta_s1_wf > 0.0005 or dev_delta_s0_intra > 0.0015)
    scale_mismatch = bool(ul_over_f_ratio < 0.25 or ul_over_f_ratio > 1.35 or abs(s0_s1_std_ratio - 1.0) > 0.25)

    if intrinsic_improved and overall_improved and not scale_mismatch:
        status = "intrinsic_gain_and_end_to_end_gain"
        rec = "Intrinsic and end-to-end metrics improved without scale mismatch; promote to multi-seed validation."
    elif intrinsic_improved and (scale_mismatch or not overall_improved):
        status = "intrinsic_gain_interface_tuning_needed"
        rec = "[Intrinsic gain + interface tuning]: Intrinsic representation improved; tune downstream head and scale calibration."
    elif overall_improved:
        status = "end_to_end_gain"
        rec = "End-to-end DEV gain observed; verify multi-seed stability."
    else:
        status = "neutral_or_regressed"
        rec = "Neutral or regressed on DEV; discard variant."
    return {"status": status, "recommendation": rec}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SCP2000 v2 univariate & fast-validation runner")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list-inputs", type=str, default="", help="Write all input paths (1 per line) and exit without training")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--enable-ptm-bridge", type=int, default=1, choices=(0, 1))
    ap.add_argument("--device", default="cuda")
    # Switch A
    ap.add_argument("--esm2-layer", default="L33", choices=VALID_ESM2_LAYERS)
    ap.add_argument("--esm2-cache-dir", default="experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M")
    # Switch B
    ap.add_argument("--warmstart-mode", default="zero_svd", choices=VALID_WARMSTART_MODES)
    ap.add_argument("--softimpute-iters", type=int, default=5)
    ap.add_argument("--game-groups-dir", default="experiments/bulk/fm_midlayer_cache_20261124/game_groups")
    # Switch C
    ap.add_argument("--modal-align-mode", default="pointwise_mse", choices=VALID_MODAL_ALIGN_MODES)
    ap.add_argument("--disp-scale-weight", type=float, default=0.05)
    # Switch D
    ap.add_argument("--vicreg-cov-mode", default="batch", choices=VALID_VICREG_COV_MODES)
    ap.add_argument("--vicreg-ema-decay", type=float, default=0.9)
    ap.add_argument("--vicreg-weight", type=float, default=0.04)
    # Switch E
    ap.add_argument("--use-muon-2d", type=int, default=0, choices=(0, 1))
    ap.add_argument("--muon-lr", type=float, default=2e-2)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--muon-ns-steps", type=int, default=5)
    # Reserved Switch F (Site-Axis OSP)
    ap.add_argument("--residual-mode", default="sign_gated", choices=VALID_RESIDUAL_MODES)
    # Wave 1 Core Mechanism Upgrades
    ap.add_argument("--use-emb-within", type=int, default=0, choices=(0, 1))
    ap.add_argument("--rna-svd-dim", type=int, default=0)
    ap.add_argument("--encoder-dropout", type=float, default=0.0)
    ap.add_argument("--encoder-wd", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.025)
    # Per-site readout residual switches
    ap.add_argument("--site-readout-mode", default="none", choices=C.VALID_SITE_READOUT_MODES)
    ap.add_argument("--site-readout-min-obs", type=int, default=100)
    ap.add_argument("--site-readout-rank", type=int, default=32)
    ap.add_argument("--site-readout-wd", type=float, default=0.1)
    ap.add_argument("--site-readout-eta", type=float, default=-1.0)
    ap.add_argument("--site-readout-anchor-gamma", type=float, default=-1.0)
    ap.add_argument("--site-readout-loso-gate", type=int, default=1, choices=(0, 1))
    ap.add_argument("--jive-pca-dim", type=int, default=192)
    ap.add_argument("--enable-prot-stoich-split", type=int, default=0, choices=(0, 1))
    ap.add_argument("--prot-fnew-only", type=int, default=0, choices=(0, 1))
    ap.add_argument("--prot-head-rank", type=int, default=32)
    # Multi-domain CLI switches
    ap.add_argument("--enable-lineage-film", type=int, default=0, choices=(0, 1))
    ap.add_argument("--enable-acute-priors", type=int, default=0, choices=(0, 1))
    ap.add_argument("--enable-oof-stage3a", type=int, default=0, choices=(0, 1))
    ap.add_argument("--single-site-dyn-weight", type=float, default=0.0)
    ap.add_argument("--stage1-warmup-epochs", type=int, default=0)
    ap.add_argument("--enable-s1-sibling-3c", type=int, default=0, choices=(0, 1))
    ap.add_argument("--enable-component-gate", type=int, default=0, choices=(0, 1))
    ap.add_argument("--multidomain-mode", default="none", choices=("none", "stage2_merge", "stage12_joint"))
    ap.add_argument("--multidomain-cache-dir", default="experiments/bulk/v2_phase2_multidomain_cache_20261125")
    ap.add_argument("--sc-loss-weight", type=float, default=0.16)
    # Multi-domain regularization & data CLI switches
    ap.add_argument("--acute-mode", default="all_samples", choices=("all_samples", "contrast_only"))
    ap.add_argument("--enable-cl-in-3c", type=int, default=0, choices=(0, 1))
    ap.add_argument("--strip-3c-on-acute-contrast", type=int, default=0, choices=(0, 1))
    ap.add_argument("--gene-input-dropout", type=float, default=0.0)
    ap.add_argument("--input-proj-wd", type=float, default=0.0)
    ap.add_argument("--encoder-init-tether-weight", type=float, default=0.0)
    ap.add_argument("--enable-phase21-full-data", type=int, default=0, choices=(0, 1))
    ap.add_argument("--rppa-loss-weight", type=float, default=0.0)
    ap.add_argument("--cophospho-loss-weight", type=float, default=0.08)
    # Input normalization & noise-gene masking switches
    ap.add_argument("--mask-noise-genes", type=int, default=0, choices=(0, 1))
    ap.add_argument("--split-prior-norm", type=int, default=0, choices=(0, 1))
    ap.add_argument("--sc-real-f0", type=int, default=0, choices=(0, 1))
    # Stage 2 gating & joint condition-head switches (old checkpoints keep False via CurriculumConfig)
    ap.add_argument("--split-prior-gated", type=int, default=1, choices=(0, 1))
    ap.add_argument("--enable-joint-cond-heads", type=int, default=1, choices=(0, 1))
    ap.add_argument("--jive-crutch-dropout", type=float, default=0.50, help="Stage 3 random dropout rate on jive_site_w S0 crutch (0.50 = 50%% crutch-free supervision)")
    ap.add_argument("--total-max-steps", type=int, default=0, help="0=full epochs; >0=cap total curriculum steps (e.g. 20 for CPU dry run)")
    ap.add_argument("--ptm-batch-size", type=int, default=128)
    # Training budget / GPU chunking
    ap.add_argument("--stage1-epochs", type=int, default=28)
    ap.add_argument("--stage2-epochs", type=int, default=26)
    ap.add_argument("--stage3-epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--cond-chunk-size", type=int, default=0, help="0=auto (4 for <18GB VRAM across 24/40/48/80GB GPUs)")
    ap.add_argument("--bootstrap-draws", type=int, default=2000)
    ap.add_argument("--ws", type=Path, default=None, help="Workspace / raw cohorts root (defaults to SCP2000_RAW_COHORTS_ROOT or SCP_ROOT)")
    ap.add_argument("--m2-ref-npz", default="")
    ap.add_argument("--m2-nb-npz", default="")
    args = ap.parse_args(argv)
    ws = args.ws if args.ws is not None else _resolve_raw_cohorts_root()
    m2_ref_path = (
        (Path(args.m2_ref_npz) if Path(args.m2_ref_npz).is_absolute() else (ws / args.m2_ref_npz))
        if args.m2_ref_npz
        else _resolve_intermediates_path(ws, DEFAULT_M2_FULL_REL, default_base="experiments/expert_runs")
    )
    m2_nb_path = (
        (Path(args.m2_nb_npz) if Path(args.m2_nb_npz).is_absolute() else (ws / args.m2_nb_npz))
        if args.m2_nb_npz
        else _resolve_intermediates_path(ws, DEFAULT_M2_NB_REL, default_base="experiments/expert_runs")
    )
    if args.list_inputs:
        from shared_program.input_manifest import collect_v2_input_files, write_input_manifest
        paths_li = collect_v2_input_files(
            ws,
            mode="train",
            esm2_cache_dir=args.esm2_cache_dir,
            game_groups_dir=args.game_groups_dir,
            multidomain_cache_dir=args.multidomain_cache_dir,
            extra_files=[str(x) for x in (m2_ref_path, m2_nb_path) if x],
        )
        return write_input_manifest(args.list_inputs, paths_li)
    if args.out is None:
        ap.error("--out is required unless --list-inputs is specified")

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["OUT_DIR"] = str(args.out)
    C.soft_check_out_dir(args.out)

    smoke = os.environ.get("EXP_SMOKE") == "1"
    # Second-0 pre-touch of evaluation ruler, caches & prior assets so bundler strace captures tail files
    C._load_official_evaluation(ws)
    _pre_paths = [
        ws / "01_data/pathway_prior/raw/progeny_20261121/progeny_human_top500.tsv",
        ws / "01_data/pathway_prior/raw/signor_20261121/signor_human_9606.tsv",
        ws / "01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv",
        ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        ws / "01_data/pathway_prior/raw/h.all.v2025.1.Hs.symbols.gmt",
        ws / "01_data/pathway_prior/raw/phosphonetworks/motifLogo.tar",
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv",
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv",
        ws / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz",
        ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py",
        ws / "experiments/bulk/t3_named_switch_prereg_20261121/results/SWITCH_LOCK.tsv",
        ws / "experiments/bulk/baselines_v4split_vma_20261118/bl4/vendor_d/calibrate.py",
        ws / "experiments/bulk/ruler_patch_20261121/ruler_patch.py",
        ws / "experiments/bulk/stage1_site_divergence_benchmark_20261120/code/core.py",
        ws / "experiments/bulk/stage1_site_divergence_benchmark_20261120/SCALE_ENDPOINTS.tsv",
        ws / "experiments/bulk/v10_heldout793_forecast_20261122/PACKAGE.yaml",
        ws / "experiments/bulk/v10_heldout793_forecast_20261122/B2/V1_T2_ALL_ROWS.npz",
        ws / "reference/cohort_materials_metadata.tsv",
        ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/METACELL_INPUT.npz",
        ws / "experiments/bulk/v2_cd4_holdout_split_20261127/METACELL_HOLDOUT_INPUT.npz",
        ws / "experiments/bulk/v2_cd4_holdout_split_20261127/cd4_frozen_release_split_pack.npz",
        ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz",
        ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv",
    ]
    for _legacy_rel in (
        "03_code/baselines_v4split_vma_20261118/bl4/vendor_d/calibrate.py",
        "03_code/pipeline/e1/experiments/bulk/ruler_patch_20261121/ruler_patch.py",
    ):
        _leg_p = ws / _legacy_rel
        if _leg_p.is_file():
            _pre_paths.append(_leg_p)
    _pre_paths.extend([m2_ref_path, m2_nb_path])
    _rna_adapter_dir = _resolve_intermediates_path(
        ws,
        "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter",
        default_base="experiments/expert_runs",
    )
    for _dir_cand in (
        Path(args.multidomain_cache_dir) if Path(args.multidomain_cache_dir).is_absolute() else (ws / args.multidomain_cache_dir),
        Path(args.esm2_cache_dir) if Path(args.esm2_cache_dir).is_absolute() else (ws / args.esm2_cache_dir),
        Path(args.game_groups_dir) if Path(args.game_groups_dir).is_absolute() else (ws / args.game_groups_dir),
        _rna_adapter_dir,
    ):
        if _dir_cand.is_dir():
            for _fp in sorted(_dir_cand.rglob("*")):
                if _fp.is_file():
                    _pre_paths.append(_fp)
    for _pp in _pre_paths:
        if _pp.is_file():
            with _pp.open("rb") as _pfh:
                _pfh.read(64)

    # Resolve cond_chunk_size (default=4 keeps Stage 2 + bridge <18GB on 24/40/48/80GB GPUs)
    chunk_sz = args.cond_chunk_size
    if chunk_sz <= 0:
        chunk_sz = 4

    s1_ep = 1 if smoke else args.stage1_epochs
    s2_ep = 1 if smoke else args.stage2_epochs
    s3_ep = 1 if smoke else args.stage3_epochs
    bsz = 2 if smoke else args.batch_size
    max_steps = 1 if smoke else 0
    b_draws = 10 if smoke else args.bootstrap_draws

    cfg = C.CurriculumConfig(
        stage1_epochs=s1_ep,
        stage2_epochs=s2_ep,
        stage3_epochs=s3_ep,
        batch_size=bsz,
        ptm_batch_size=0 if smoke else int(args.ptm_batch_size),
        weight_decay=args.weight_decay,
        vicreg_weight=args.vicreg_weight,
        bootstrap_draws=b_draws,
        esm2_layer=args.esm2_layer,
        esm2_cache_dir=args.esm2_cache_dir,
        warmstart_mode=args.warmstart_mode,
        softimpute_iters=1 if smoke else args.softimpute_iters,
        game_groups_dir=args.game_groups_dir,
        modal_align_mode=args.modal_align_mode,
        disp_scale_weight=args.disp_scale_weight,
        vicreg_cov_mode=args.vicreg_cov_mode,
        vicreg_ema_decay=args.vicreg_ema_decay,
        use_muon_2d=bool(args.use_muon_2d),
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        residual_mode=args.residual_mode,
        use_emb_within=bool(args.use_emb_within),
        rna_svd_dim=args.rna_svd_dim,
        encoder_dropout=args.encoder_dropout,
        encoder_weight_decay=args.encoder_wd,
        site_readout_mode=args.site_readout_mode,
        site_readout_min_obs=args.site_readout_min_obs,
        site_readout_rank=args.site_readout_rank,
        site_readout_wd=args.site_readout_wd,
        site_readout_eta=args.site_readout_eta,
        site_readout_anchor_gamma=args.site_readout_anchor_gamma,
        site_readout_loso_gate=bool(args.site_readout_loso_gate),
        jive_pca_dim=args.jive_pca_dim,
        enable_prot_stoich_split=bool(args.enable_prot_stoich_split),
        prot_fnew_only=bool(args.prot_fnew_only),
        prot_head_rank=args.prot_head_rank,
        enable_lineage_film=bool(args.enable_lineage_film),
        enable_acute_priors=bool(args.enable_acute_priors),
        enable_oof_stage3a=bool(args.enable_oof_stage3a),
        single_site_dyn_weight=args.single_site_dyn_weight,
        stage1_warmup_epochs=args.stage1_warmup_epochs,
        enable_s1_sibling_3c=bool(args.enable_s1_sibling_3c),
        enable_component_gate=bool(args.enable_component_gate),
        multidomain_mode=args.multidomain_mode,
        multidomain_cache_dir=args.multidomain_cache_dir,
        sc_loss_weight=args.sc_loss_weight,
        acute_mode=args.acute_mode,
        enable_cl_in_3c=bool(args.enable_cl_in_3c),
        strip_3c_on_acute_contrast=bool(args.strip_3c_on_acute_contrast),
        gene_input_dropout=args.gene_input_dropout,
        input_proj_wd=args.input_proj_wd,
        encoder_init_tether_weight=args.encoder_init_tether_weight,
        enable_phase21_full_data=bool(args.enable_phase21_full_data),
        rppa_loss_weight=args.rppa_loss_weight,
        cophospho_loss_weight=args.cophospho_loss_weight,
        mask_noise_genes=bool(args.mask_noise_genes),
        split_prior_norm=bool(args.split_prior_norm),
        sc_real_f0=bool(args.sc_real_f0),
        split_prior_gated=bool(args.split_prior_gated and args.split_prior_norm),
        enable_joint_cond_heads=bool(args.enable_joint_cond_heads and args.multidomain_mode != "none"),
        jive_crutch_dropout=(float(args.jive_crutch_dropout) if (args.enable_joint_cond_heads and args.site_readout_mode == "jive_anchor_loso") else 0.0),
        total_max_steps=0 if smoke else int(args.total_max_steps),
        cond_chunk_size=chunk_sz,
        max_steps_per_epoch=max_steps,
    )

    ds = C.load_curriculum_dataset(ws, config=cfg)
    if cfg.split_prior_norm and ds.rna_keys is not None:
        from shared_program.phase24_surgical_fixes import export_literature_ieg_provenance_tsv
        export_literature_ieg_provenance_tsv(args.out / "LITERATURE_EGF_IGF1_PI3K_TARGETS_PROVENANCE.tsv", ds.rna_keys)

    # Open reference M2 Seed 1 npz files right away so remote job bundlers include them
    m2_ref_pred: Optional[Dict[str, Any]] = None
    m2_nb_pred: Optional[Dict[str, Any]] = None
    for rp, target_kind in ((m2_ref_path, "full"), (m2_nb_path, "nb")):
        if rp.is_file():
            if smoke:
                with rp.open("rb") as _fh:
                    _fh.read(64)
                continue
            with np.load(rp, allow_pickle=False) as z:
                loaded = {
                    "yhat_b2": z["yhat_b2"].astype(np.float64),
                    "Fnew_b2": z["Fnew_b2"].astype(np.float64),
                    "D_b2": (z["yhat_b2"] - z["Fnew_b2"]).astype(np.float64),
                    "drift_ratio": float(np.asarray(z["drift_ratio"]).ravel()[0]),
                }
            if target_kind == "full":
                m2_ref_pred = loaded
            else:
                m2_nb_pred = loaded

    fast_fit_pack: Dict[str, Any] = {"ws": ws, "ds": ds}
    fast_static_pack: Dict[str, Any] = {}
    s2_fast_metrics: Dict[str, float] = {}

    def _stage2_end_hook(*h_args: Any, **h_kwargs: Any) -> Dict[str, float]:
        m_h = h_kwargs.get("model")
        if m_h is None:
            for a_h in h_args:
                if isinstance(a_h, torch.nn.Module):
                    m_h = a_h
                    break
                if isinstance(a_h, Mapping) and "model" in a_h:
                    m_h = a_h["model"]
                    break
        if m_h is None:
            return {}
        dev_h = next(m_h.parameters()).device
        res_s2 = _eval_fast_cd4_and_qurie(m_h, fast_fit_pack, fast_static_pack, dev_h)
        if "CD4_metacell_r_D_shared" in res_s2:
            s2_fast_metrics["s2_CD4_metacell_r_D_shared"] = float(res_s2["CD4_metacell_r_D_shared"])
        if "QuRIE_sign_acc" in res_s2:
            s2_fast_metrics["s2_QuRIE_sign_acc"] = float(res_s2["QuRIE_sign_acc"])
        return dict(s2_fast_metrics)

    train_v2_curriculum = getattr(C, "train_v2_curriculum", C.train_curriculum_seed)
    train_extra_kw: Dict[str, Any] = {}
    if "stage2_end_hook" in inspect.signature(train_v2_curriculum).parameters:
        train_extra_kw["stage2_end_hook"] = _stage2_end_hook

    trained = train_v2_curriculum(
        ds,
        seed=args.seed,
        config=cfg,
        device_str=args.device,
        enable_ptm_bridge=bool(args.enable_ptm_bridge),
        sensor_out_dir=args.out,
        **train_extra_kw,
    )
    ckpt_sha = "smoke" if smoke else C._save_seed_checkpoint(args.out / f"seed{args.seed}_ckpt.pt", trained, cfg)

    fast_static_pack["pack"] = trained["pack"]
    fast_static_pack["cond_pack"] = trained["cond_pack"]
    fast_static_pack.pop("_dev_tensors", None)
    final_fast_mc = _eval_fast_cd4_and_qurie(
        trained["model"],
        fast_fit_pack,
        fast_static_pack,
        next(trained["model"].parameters()).device,
    )

    if smoke or (args.total_max_steps > 0 and args.device == 'cpu'):
        # Subsample DEV forward in EXP_SMOKE=1 or CPU step-capped dry run so CPU smoke finishes well under 120s while testing full pipeline!
        model = trained["model"]
        pack = trained["pack"]
        cond_pack = trained["cond_pack"]
        dev_dev = next(model.parameters()).device
        n_sub = min(2, len(ds.dev_rna))
        with torch.no_grad():
            o_sm = model.forward_catalogue(
                torch.from_numpy(ds.dev_rna[:n_sub]).to(dev_dev),
                torch.from_numpy(ds.dev_priors[:n_sub]).to(dev_dev),
                torch.from_numpy(ds.dev_group_ids[:n_sub]).to(dev_dev),
                torch.from_numpy(ds.fit_rna[:64]).to(dev_dev),
                torch.from_numpy(ds.fit_priors[:64]).to(dev_dev),
                torch.from_numpy(ds.fit_group_ids[:64]).to(dev_dev),
                torch.from_numpy(ds.local_site_feat).to(dev_dev),
                torch.from_numpy(ds.intra_site_feat).to(dev_dev),
                torch.from_numpy(ds.parent_ctx_feat).to(dev_dev),
                pack,
                torch.from_numpy(ds.scored_site_indices).to(dev_dev),
                torch.from_numpy(ds.dev_F0[:n_sub]).to(dev_dev),
                torch.from_numpy(ds.dev_delta_protein[:n_sub]).to(dev_dev),
                cond_site_pack=cond_pack,
                cond_scored_positions=torch.from_numpy(ds.cond_scored_positions).to(dev_dev),
                cond_full_indices=torch.from_numpy(ds.cond_full_indices).to(dev_dev),
                sample_chunk_size=n_sub,
                esm2_mid_z=torch.from_numpy(ds.esm2_mid_z).to(dev_dev) if ds.esm2_mid_z is not None else None,
                non_esm_local_feat=torch.from_numpy(ds.non_esm_local_feat).to(dev_dev) if ds.non_esm_local_feat is not None else None,
                non_esm_intra_feat=torch.from_numpy(ds.non_esm_intra_feat).to(dev_dev) if ds.non_esm_intra_feat is not None else None,
            )
            # Tile to DEV shape only in smoke mode so downstream scorers/TSV writers get verified end-to-end
            reps = (len(ds.dev_rna) + n_sub - 1) // n_sub
            b2 = ds.b2_in_scored
            yh_s = np.tile(o_sm.yhat.cpu().numpy()[:, b2], (reps, 1))[: len(ds.dev_rna)].astype(np.float64)
            fn_s = np.tile(o_sm.Fnew.cpu().numpy()[:, b2], (reps, 1))[: len(ds.dev_rna)].astype(np.float64)
            pr_s = np.tile(o_sm.program.cpu().numpy()[:, b2], (reps, 1))[: len(ds.dev_rna)].astype(np.float64)
            rs_s = np.tile(o_sm.residual.cpu().numpy()[:, b2], (reps, 1))[: len(ds.dev_rna)].astype(np.float64)
            dy_s = np.tile(o_sm.D.cpu().numpy()[:, b2], (reps, 1))[: len(ds.dev_rna)].astype(np.float64)
            sr_s = (
                np.tile(o_sm.site_readout.cpu().numpy()[:, b2], (reps, 1))[: len(ds.dev_rna)].astype(np.float64)
                if o_sm.site_readout is not None
                else np.zeros_like(dy_s)
            )
            active_sites_cnt = (
                int((model.site_readout_gate > 0).sum().item())
                if model.site_readout_gate is not None
                else 0
            )
            pred = {
                "yhat_b2": yh_s,
                "F0_b2": ds.dev_F0[:, b2].astype(np.float64),
                "Fnew_b2": fn_s,
                "program_b2": pr_s,
                "residual_b2": rs_s,
                "D_b2": dy_s,
                "site_readout_b2": sr_s,
                "site_readout_mode": cfg.site_readout_mode,
                "site_readout_active_sites": active_sites_cnt,
                "emb_256": o_sm.delta_condition.cpu().numpy(),
                "Usteady": o_sm.Usteady.cpu().numpy(),
                "deltaU": o_sm.deltaU.cpu().numpy(),
                "Lstatic": o_sm.Lstatic.cpu().numpy(),
                "delta_condition": o_sm.delta_condition.cpu().numpy(),
                "drift_ratio": 0.30,
                "budget": {k: float(v.item()) if v.ndim == 0 else v.cpu().tolist() for k, v in o_sm.budget.items()},
                "film_modulation": {k: float(v.item()) for k, v in o_sm.film_modulation.items()},
            }
    else:
        pred = C.predict_dev_arm(trained, ds)

    if not smoke:
        np.savez_compressed(
            args.out / "dev_pred.npz",
            yhat_b2=pred["yhat_b2"],
            Fnew_b2=pred["Fnew_b2"],
            program_b2=pred["program_b2"],
            residual_b2=pred["residual_b2"],
            D_total_b2=pred["D_b2"],
            site_readout_b2=pred.get("site_readout_b2", np.zeros_like(pred["D_b2"])),
            drift_ratio=np.array([pred["drift_ratio"]], dtype=np.float64),
        )

    arms_to_score: Dict[str, Dict[str, Any]] = {"candidate": pred}
    if m2_ref_pred is not None and not smoke:
        arms_to_score["full_v2"] = m2_ref_pred
    score_rows, _ = C.score_dev_predictions(
        ds, arms_to_score, root=ws, bootstrap_draws=b_draws
    )
    C.write_tsv(args.out / "DEV_SCORES.tsv", score_rows)

    lookup = {
        (r["kind"], r["forecast"], r["tier"], r["arm"], r["anchor"]): r for r in score_rows
    }
    intra_cand = compute_within_study_intra_parent_ranking(ds, pred["D_b2"])
    intra_m2 = (
        compute_within_study_intra_parent_ranking(ds, m2_ref_pred["D_b2"])
        if (m2_ref_pred is not None and not smoke)
        else {}
    )
    s2_relaxed = compute_s2_relaxed_site_pcc(ds, pred["yhat_b2"], pred["F0_b2"])
    pw_dev_entry = compute_pathway_dev_entry(ds, pred, ds.pathway_sites or {})
    from shared_program.phase24_surgical_fixes import compute_dev_uncentered_site_patient_4metrics
    unc_4m = compute_dev_uncentered_site_patient_4metrics(ds, pred["yhat_b2"])

    # Dual-Layer Sensors on DEV
    obs_b2 = ds.dev_mask[:, ds.b2_in_scored]
    a_obs = pred["program_b2"][obs_b2]
    r_obs = pred["residual_b2"][obs_b2]
    d_obs = pred["D_b2"][obs_b2]
    fn_obs = pred["Fnew_b2"][obs_b2]
    sr_arr = pred.get("site_readout_b2")
    if sr_arr is not None:
        sr_obs = sr_arr[obs_b2]
        site_readout_rms = float(np.sqrt(np.mean(sr_obs ** 2))) if len(sr_obs) else 0.0
    else:
        site_readout_rms = 0.0
    site_readout_mode = str(pred.get("site_readout_mode", cfg.site_readout_mode))
    site_readout_active_sites = int(pred.get("site_readout_active_sites", 0))

    var_r_over_d = float(np.var(r_obs) / max(np.var(d_obs), 1e-12))
    rms_r_over_d = float(np.sqrt(np.mean(r_obs ** 2)) / max(np.sqrt(np.mean(d_obs ** 2)), 1e-12))
    corr_a_r = float(np.corrcoef(a_obs, r_obs)[0, 1]) if len(a_obs) > 10 and np.std(r_obs) > 1e-12 else 0.0
    ul_over_f_ratio = float(np.sqrt(np.mean(a_obs ** 2)) / max(np.sqrt(np.mean(fn_obs ** 2)), 1e-12))

    # Bridge interface diff vs M2 no-bridge if available
    bridge_diff_rms = float("nan")
    bridge_orth_frac = float("nan")
    if m2_nb_pred is not None:
        d_nb = m2_nb_pred["D_b2"][obs_b2]
        diff_nb = d_obs - d_nb
        bridge_diff_rms = float(np.sqrt(np.mean(diff_nb ** 2)))
        proj_coeff = float(np.dot(d_obs, d_nb) / max(np.dot(d_nb, d_nb), 1e-12))
        orth_vec = d_obs - proj_coeff * d_nb
        bridge_orth_frac = float(np.sqrt(np.mean(orth_vec ** 2)) / max(np.sqrt(np.mean(d_obs ** 2)), 1e-12))

    dev_emb_spec = compute_svd_spectrum_stats(pred["emb_256"])
    dev_emb_btw_share = compute_between_study_var_share(pred["emb_256"], ds.dev_studies[: len(pred["emb_256"])])
    dev_dc_spec = compute_svd_spectrum_stats(pred["delta_condition"])
    dev_u_spec = compute_svd_spectrum_stats(pred["Usteady"])
    dev_du_spec = compute_svd_spectrum_stats(pred["deltaU"])
    l_spec = compute_svd_spectrum_stats(pred["Lstatic"])

    delta_vs_m2_s1_wf = (
        lookup[("site_pcc_delta", "without_F", "S1", "candidate", "full_v2")]["value"]
        if ("site_pcc_delta", "without_F", "S1", "candidate", "full_v2") in lookup
        else 0.0
    )
    delta_vs_m2_s0_intra = (
        intra_cand["S0_intra_parent_pcc"] - intra_m2.get("S0_intra_parent_pcc", intra_cand["S0_intra_parent_pcc"])
    )
    s0_s1_std_ratio = trained["train_sensors"]["switch_A_site_tower"]["interface"]["s0_vs_s1_shallow_std_ratio"]

    attrib = classify_dual_layer_attribution(
        dev_delta_s1_wf=delta_vs_m2_s1_wf,
        dev_delta_s0_intra=delta_vs_m2_s0_intra,
        dev_du_er=dev_du_spec["effective_rank_entropy"],
        dev_emb_er=dev_emb_spec["effective_rank_entropy"],
        ul_over_f_ratio=ul_over_f_ratio,
        s0_s1_std_ratio=s0_s1_std_ratio,
    )

    dual_layer_report = {
        "config": asdict(cfg),
        "seed": args.seed,
        "enable_ptm_bridge": bool(args.enable_ptm_bridge),
        "checkpoint_sha256": ckpt_sha,
        "site_readout_mode": site_readout_mode,
        "site_readout_active_sites": site_readout_active_sites,
        "site_readout_rms": site_readout_rms,
        "module_intrinsic_sensors": {
            "dev_emb_256_spectrum": dev_emb_spec,
            "dev_delta_c_256_spectrum": dev_dc_spec,
            "dev_Usteady_64_spectrum": dev_u_spec,
            "dev_deltaU_64_spectrum": dev_du_spec,
            "Lstatic_64_spectrum": l_spec,
            "pathway_dev_entry": pw_dev_entry,
            "within_study_intra_parent_ranking": intra_cand,
            "switch_specific_train_intrinsic": {
                k: (v.get("intrinsic", v) if isinstance(v, dict) else v) for k, v in trained["train_sensors"].items()
            },
        },
        "interface_coupling_sensors": {
            "Lstatic_rms": l_spec["rms"],
            "UL_over_Fnew_rms_ratio": ul_over_f_ratio,
            "var_R_over_var_D": var_r_over_d,
            "rms_R_over_rms_D": rms_r_over_d,
            "corr_A_R": corr_a_r,
            "drift_ratio": pred["drift_ratio"],
            "site_readout_mode": site_readout_mode,
            "site_readout_active_sites": site_readout_active_sites,
            "site_readout_rms": site_readout_rms,
            "film_modulation": pred["film_modulation"],
            "rms_D_minus_nobridge": bridge_diff_rms,
            "orth_increment_frac_vs_nobridge": bridge_orth_frac,
            "switch_specific_train_interface": {
                k: (v.get("interface", {}) if isinstance(v, dict) else {}) for k, v in trained["train_sensors"].items()
            },
        },
        "attribution": attrib,
    }
    (args.out / "dual_layer_sensors.json").write_text(
        json.dumps(dual_layer_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write predictions.tsv against M2 Seed 1 baseline (or v1.0.1 if M2 ref absent)
    ybase_for_tsv = m2_ref_pred["yhat_b2"] if m2_ref_pred is not None else ds.v101_dev_base
    write_platform_predictions_tsv(args.out / "predictions.tsv", ds, pred["yhat_b2"], ybase_for_tsv, max_rows=(5000 if smoke else 120_000))

    def _g(kind: str, fc: str, tier: str, arm: str = "candidate", anc: str = "") -> float:
        r = lookup.get((kind, fc, tier, arm, anc))
        return float(r["value"]) if r is not None else float("nan")

    metrics_flat = {
        "S0_pcc_total": _g("site_pcc", "total", "S0"),
        "S0_pcc_without_F": _g("site_pcc", "without_F", "S0"),
        "S1_pcc_total": _g("site_pcc", "total", "S1"),
        "S1_pcc_without_F": _g("site_pcc", "without_F", "S1"),
        "S2_pcc_total_ge8": s2_relaxed["S2_site_pcc_total"],
        "S2_pcc_without_F_ge8": s2_relaxed["S2_site_pcc_without_F"],
        "S0_intra_parent_pcc": intra_cand["S0_intra_parent_pcc"],
        "S1_intra_parent_pcc": intra_cand["S1_intra_parent_pcc"],
        "S0_fixed_pair_within_study": _g("fixed_pair", "within_study", "S0"),
        "S1_fixed_pair_within_study": _g("fixed_pair", "within_study", "S1"),
        "delta_vs_m2_S0_total": _g("site_pcc_delta", "total", "S0", "candidate", "full_v2"),
        "delta_vs_m2_S1_total": _g("site_pcc_delta", "total", "S1", "candidate", "full_v2"),
        "delta_vs_m2_S1_without_F": _g("site_pcc_delta", "without_F", "S1", "candidate", "full_v2"),
        "delta_vs_m2_S0_intra_parent": delta_vs_m2_s0_intra,
        "vic_w_eff": float(trained.get("vic_w_eff", cfg.vicreg_weight)),
        "dev_emb_256_eff_rank": dev_emb_spec["effective_rank_entropy"],
        "dev_emb_between_study_share": dev_emb_btw_share,
        "dev_delta_c_256_eff_rank": dev_dc_spec["effective_rank_entropy"],
        "post_warmstart_dev_dyn_pcc": trained["train_sensors"].get("trajectory_checkpoints", {}).get("1_post_warmstart", {}).get("dev_dyn_pcc", float("nan")),
        "s1_ep1_dev_emb_eff_rank": trained["train_sensors"].get("trajectory_checkpoints", {}).get("2a_stage1_ep1", {}).get("dev_emb_eff_rank", float("nan")),
        "s1_ep1_dev_emb_between_study_share": trained["train_sensors"].get("trajectory_checkpoints", {}).get("2a_stage1_ep1", {}).get("dev_emb_between_study_share", float("nan")),
        "s1_end_dev_dyn_pcc": trained["train_sensors"].get("trajectory_checkpoints", {}).get("2c_stage1_end", {}).get("dev_dyn_pcc", float("nan")),
        "rrrr_best_lambda": trained["train_sensors"]["switch_B_warmstart"]["intrinsic"].get("rrrr_best_lambda", float("nan")),
        "rrrr_study_cv_pcc": trained["train_sensors"]["switch_B_warmstart"]["intrinsic"].get("rrrr_study_cv_pcc", float("nan")),
        "dev_Usteady_64_eff_rank": dev_u_spec["effective_rank_entropy"],
        "dev_deltaU_64_eff_rank": dev_du_spec["effective_rank_entropy"],
        "dev_Usteady_tail16_var": dev_u_spec["tail16_var_frac"],
        "dev_deltaU_tail16_var": dev_du_spec["tail16_var_frac"],
        "Lstatic_eff_rank": l_spec["effective_rank_entropy"],
        "UL_over_Fnew_rms_ratio": ul_over_f_ratio,
        "rms_R_over_rms_D": rms_r_over_d,
        "corr_A_R": corr_a_r,
        "drift_ratio": pred["drift_ratio"],
        "fit_dyn_pcc": trained["train_sensors"]["generalization_and_saturation"]["fit_dynamic_pcc"],
        "dev_dyn_pcc": trained["train_sensors"]["generalization_and_saturation"]["dev_dynamic_pcc"],
        "fit_dev_pcc_gap": trained["train_sensors"]["generalization_and_saturation"]["fit_to_dev_pcc_gap"],
        "dev_sign_mismatch": trained["train_sensors"]["generalization_and_saturation"]["dev_program_sign_mismatch_rate"],
        "dev_res_tanh_sat80": trained["train_sensors"]["generalization_and_saturation"]["dev_residual_tanh_sat_gt80pct"],
        "dev_res_tanh_mean": trained["train_sensors"]["generalization_and_saturation"]["dev_residual_tanh_mean"],
        "PI3K_entry_gt50": pw_dev_entry.get("PI3K_AKT_MTOR", {}).get("entry_rate_gt_50pct", float("nan")),
        "MTORC1_entry_gt50": pw_dev_entry.get("MTORC1", {}).get("entry_rate_gt_50pct", float("nan")),
        "ERBB_entry_gt50": pw_dev_entry.get("ERBB_CORE", {}).get("entry_rate_gt_50pct", float("nan")),
        "site_readout_mode": site_readout_mode,
        "site_readout_active_sites": site_readout_active_sites,
        "site_readout_rms": site_readout_rms,
        "site_readout_eta_used": trained["train_sensors"].get("site_readout", {}).get("eta_used", float("nan")),
        "site_readout_selected_lambda": trained["train_sensors"].get("site_readout", {}).get("selected_lambda", float("nan")),
        "site_readout_anchor_gamma": trained["train_sensors"].get("site_readout", {}).get("selected_anchor_gamma", float("nan")),
        "fit_loso_readout_mean_site_pcc": trained["train_sensors"].get("site_readout", {}).get("fit_loso_readout_mean_site_pcc", float("nan")),
        "fit_loso_readout_pooled_pcc": trained["train_sensors"].get("site_readout", {}).get("fit_loso_readout_pooled_pcc", float("nan")),
        "fit_loso_positive_frac": trained["train_sensors"].get("site_readout", {}).get("loso_positive_frac", float("nan")),
        "eta10_control_loso_mean_site_pcc": trained["train_sensors"].get("site_readout", {}).get("eta10_control_loso_mean_site_pcc", float("nan")),
        "enable_prot_stoich_split": bool(cfg.enable_prot_stoich_split),
        "prot_fnew_only": bool(cfg.prot_fnew_only),
        "prot_post_study_oof_pcc": trained["train_sensors"].get("prot_stoich_split", {}).get("prot_post_study_oof_pcc", float("nan")),
        "stage3a_eta_oof_used": trained["train_sensors"].get("prot_stoich_split", {}).get("stage3a_eta_oof_used", float("nan")),
        "gamma_comp_dsh": trained["train_sensors"].get("site_readout", {}).get("gamma_comp_dsh", float("nan")),
        "gamma_comp_3c": trained["train_sensors"].get("site_readout", {}).get("gamma_comp_3c", float("nan")),
        "n_s1_sibling_borrowed": trained["train_sensors"].get("site_readout", {}).get("n_s1_sibling_borrowed", 0),
        "n_rescued_cl_cold_s0": trained["train_sensors"].get("site_readout", {}).get("n_rescued_cl_cold_s0", 0),
        "n_blended_cl_warm_s0": trained["train_sensors"].get("site_readout", {}).get("n_blended_cl_warm_s0", 0),
        "multidomain_mode": cfg.multidomain_mode,
        "mask_noise_genes": bool(cfg.mask_noise_genes),
        "split_prior_norm": bool(cfg.split_prior_norm),
        "split_prior_gated": bool(cfg.split_prior_gated),
        "enable_joint_cond_heads": bool(cfg.enable_joint_cond_heads),
        "sc_real_f0": bool(cfg.sc_real_f0),
        **{
            k: v
            for k, v in trained["train_sensors"].get("condition_heads_and_split_gate", {}).items()
            if isinstance(v, (int, float, bool))
        },
        "dev_s0_site_pearson_median": unc_4m["dev_s0_site_pearson_median"],
        "dev_s0_site_cosine_median": unc_4m["dev_s0_site_cosine_median"],
        "dev_s0_patient_pearson_median": unc_4m["dev_s0_patient_pearson_median"],
        "dev_s0_patient_cosine_median": unc_4m["dev_s0_patient_cosine_median"],
        "single_site_parent_pooled_pcc": intra_cand.get("single_site_parent_pooled_pcc", float("nan")),
        **s2_fast_metrics,
        "CD4_metacell_r_D_shared": final_fast_mc.get("CD4_metacell_r_D_shared", float("nan")),
        "CD4_metacell_r_Y_hat": final_fast_mc.get("CD4_metacell_r_Y_hat", float("nan")),
        "QuRIE_sign_acc": final_fast_mc.get("QuRIE_sign_acc", float("nan")),
        "QuRIE_mean_signed_shift": final_fast_mc.get("QuRIE_mean_signed_shift", float("nan")),
    }
    clean_metrics: Dict[str, Any] = {}
    for k, v in metrics_flat.items():
        if isinstance(v, str):
            clean_metrics[k] = v
        elif isinstance(v, bool):
            clean_metrics[k] = v
        elif isinstance(v, int):
            clean_metrics[k] = int(v)
        elif isinstance(v, float) and math.isfinite(v):
            clean_metrics[k] = round(float(v), 6)
    (args.out / "metrics.json").write_text(json.dumps(clean_metrics, indent=2), encoding="utf-8")

    # Emit ready-to-post Markdown summary
    md = [
        f"### Univariate DEV Summary (`site_readout={cfg.site_readout_mode}`, `emb_within={cfg.use_emb_within}`, `svd={cfg.rna_svd_dim}`, `do={cfg.encoder_dropout}`, `enc_wd={cfg.encoder_weight_decay}`, `warmstart={cfg.warmstart_mode}`, `cov={cfg.vicreg_cov_mode}`, `vic_w_eff={metrics_flat['vic_w_eff']:.3f}`, `esm2={cfg.esm2_layer}`, `align={cfg.modal_align_mode}`, `muon={cfg.use_muon_2d}`, `res={cfg.residual_mode}`)\n",
        f"- **Dual-Layer Attribution**: `{attrib['status']}` - {attrib['recommendation']}",
        f"- **Training Trajectory**: `1_post_warmstart DEV r` = **{metrics_flat['post_warmstart_dev_dyn_pcc']:.4f}** | `Stage1 ep1 DEV emb_er` = **{metrics_flat['s1_ep1_dev_emb_eff_rank']:.2f}** (`btw_study={metrics_flat['s1_ep1_dev_emb_between_study_share']:.4f}`) | `Stage1 end DEV r` = **{metrics_flat['s1_end_dev_dyn_pcc']:.4f}** | `Final FIT r -> DEV r` = **{metrics_flat['fit_dyn_pcc']:.4f} -> {metrics_flat['dev_dyn_pcc']:.4f}** (`gap={metrics_flat['fit_dev_pcc_gap']:+.4f}`, `DEV sign_mismatch={metrics_flat['dev_sign_mismatch']:.4f}`)",
        f"- **Representation Effective Rank**: `emb(256)` **{dev_emb_spec['effective_rank_entropy']:.2f}** (`btw_study={dev_emb_btw_share:.4f}`) | `delta_c(256)` **{dev_dc_spec['effective_rank_entropy']:.2f}** | `Usteady(64)` **{dev_u_spec['effective_rank_entropy']:.2f}** (`tail16={dev_u_spec['tail16_var_frac']:.4f}`) | `deltaU(64)` **{dev_du_spec['effective_rank_entropy']:.2f}** (`tail16={dev_du_spec['tail16_var_frac']:.4f}`) | `Lstatic(64)` **{l_spec['effective_rank_entropy']:.2f}**",
        f"- **Interface Balance**: `vic_w_eff` = **{metrics_flat['vic_w_eff']:.3f}** | `RMS(<U,L>)/RMS(Fnew)` = **{ul_over_f_ratio:.4f}** | `Var(R)/Var(D)` = **{var_r_over_d:.4f}** | `RMS(R)/RMS(D)` = **{rms_r_over_d:.4f}** | `corr(A, R)` = **{corr_a_r:+.4f}** | `drift_ratio` = **{pred['drift_ratio']:.4f}**",
        f"- **Pathway Entry Rate (>50%)**: PI3K-AKT-mTOR **{metrics_flat['PI3K_entry_gt50']:.3f}** | mTORC1 **{metrics_flat['MTORC1_entry_gt50']:.3f}** | ERBB **{metrics_flat['ERBB_entry_gt50']:.3f}**",
        f"- **FIT Site Readout (LOSO-CV)**: `eta_used` = **{metrics_flat['site_readout_eta_used']:.4f}** | `FIT LOSO mean_site_r` = **{metrics_flat['fit_loso_readout_mean_site_pcc']:.4f}** (`eta=1.0 ctrl={metrics_flat['eta10_control_loso_mean_site_pcc']:.4f}`) | `FIT LOSO pooled_r` = **{metrics_flat['fit_loso_readout_pooled_pcc']:.4f}** | `LOSO>0 frac` = **{metrics_flat['fit_loso_positive_frac']:.4f}** | `prot_post OOF r` = **{metrics_flat['prot_post_study_oof_pcc']:.4f}**",
        f"- **DEV Core Metrics**: S0 Total **{metrics_flat['S0_pcc_total']:.4f}** (`{metrics_flat['delta_vs_m2_S0_total']:+.4f}`) | S0 w/o F **{metrics_flat['S0_pcc_without_F']:.4f}** | S1 Total **{metrics_flat['S1_pcc_total']:.4f}** (`{metrics_flat['delta_vs_m2_S1_total']:+.4f}`) | S1 w/o F **{metrics_flat['S1_pcc_without_F']:.4f}** (`{metrics_flat['delta_vs_m2_S1_without_F']:+.4f}`) | S0 fixed_pair **{metrics_flat['S0_fixed_pair_within_study']:.4f}** | S1 fixed_pair **{metrics_flat['S1_fixed_pair_within_study']:.4f}** | S0 intra-parent **{metrics_flat['S0_intra_parent_pcc']:.4f}** (`{delta_vs_m2_s0_intra:+.4f}`) | S1 intra-parent **{metrics_flat['S1_intra_parent_pcc']:.4f}**\n",
    ]
    (args.out / "UNIVARIATE_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("DONE_UNIVARIATE_RUN", json.dumps(clean_metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
