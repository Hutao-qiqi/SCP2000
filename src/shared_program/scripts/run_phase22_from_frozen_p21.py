#!/usr/bin/env python3
"""Executes post-backbone neural leave-one-study-out per-site adjustment and drug perturbation
head training starting from frozen backbone checkpoints. It extracts pure neural hidden
states, fits observation-count-shrunk per-site readouts, freezes backbone weights while
training forward drug heads, and runs bootstrap comparisons across external and perturbation
benchmarks. This isolates post-backbone adaptation gains from underlying representation
learning.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import torch
from torch.nn import functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from shared_program import curriculum as C
from shared_program.phase22_post_backbone import (
    ForwardDrugPerturbationHead,
    encode_drug_target_vector,
    fit_neural_hidden_projector,
    solve_neural_hidden_loso_delta_w,
    transform_neural_hidden,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_v2_univariate import (
    compute_s2_relaxed_site_pcc,
    compute_within_study_intra_parent_ranking,
)


@torch.no_grad()
def extract_pure_neural_states_and_preds(
    sb: Mapping[str, Any],
    ds: C.PreparedDataset,
    rna: np.ndarray,
    priors: np.ndarray,
    dp: np.ndarray,
    f0: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    within_cohort_center: bool = False,
) -> Dict[str, np.ndarray]:
    """Run frozen neural backbone with `Delta W_s = 0` (`jive_ready` bypassed) and strict B=1 == B=N default."""
    model = sb["model"]
    dev = next(model.parameters()).device
    old_jive_ready = bool(model.jive_ready.item()) if model.jive_ready is not None else False
    if model.jive_ready is not None:
        model.jive_ready.fill_(False)
    try:
        out_ext = G4.forward_v2_external(
            sb, ds, rna, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids,
            within_cohort_center=within_cohort_center,
        )
        r_t = torch.from_numpy(rna.astype(np.float32)).to(dev)
        p_t = torch.from_numpy(priors.astype(np.float32)).to(dev)
        g_t = torch.from_numpy(group_ids.astype(np.int64)).to(dev)
        r_ref = torch.from_numpy((ref_rna if ref_rna is not None else ds.fit_rna).astype(np.float32)).to(dev)
        p_ref = torch.from_numpy((ref_priors if ref_priors is not None else ds.fit_priors).astype(np.float32)).to(dev)
        g_ref = torch.from_numpy((ref_group_ids if ref_group_ids is not None else ds.fit_group_ids).astype(np.int64)).to(dev)
        if within_cohort_center:
            eff_g_t = g_t
        else:
            max_g = int(max(int(g_t.max().item()) if g_t.numel() else 0, int(g_ref.max().item()) if g_ref.numel() else 0)) + 1
            ref_has = torch.zeros((max_g,), dtype=torch.bool, device=dev)
            if g_ref.numel():
                ref_has.index_fill_(0, g_ref.clamp(0, max_g - 1), True)
            known_row = (g_t >= 0) & (g_t < max_g) & ref_has.index_select(0, g_t.clamp(0, max_g - 1))
            uniq_unseen = max(max_g, 10000) + torch.arange(g_t.shape[0], device=dev, dtype=torch.long)
            eff_g_t = torch.where(known_row, g_t, uniq_unseen)
        eff_p = model.augment_priors(r_t, p_t)
        eff_pr = model.augment_priors(r_ref, p_ref)
        emb_w, delta_c = model.sample_encoder.anchored(r_t, eff_p, eff_g_t, r_ref, eff_pr, g_ref, deterministic=True)
        samp_res = model.residual_sample(emb_w if model.config.use_emb_within else (emb_w + delta_c))
        c_lin = (
            model.lineage_encoder(
                r_t, eff_p, ref_fit_rna=r_ref, ref_fit_full_priors=eff_pr, group_ids=eff_g_t, deterministic=True
            )
            if model.lineage_encoder is not None
            else delta_c
        )
        out_ext["u_prog"] = (out_ext["Usteady"] + out_ext["deltaU"]).astype(np.float32)
        out_ext["emb_within"] = emb_w.cpu().numpy().astype(np.float32)
        out_ext["samp_res"] = samp_res.cpu().numpy().astype(np.float32)
        out_ext["c_lineage"] = c_lin.cpu().numpy().astype(np.float32)
        return out_ext
    finally:
        if model.jive_ready is not None:
            model.jive_ready.fill_(old_jive_ready)


def fit_phase22_seed_bundle(
    ckpt_path: Path,
    ds: C.PreparedDataset,
    md_arrays: Optional[Mapping[str, np.ndarray]],
    kins_vocab: Sequence[str],
    kin_to_scored_mask: np.ndarray,
    device: torch.device,
    *,
    min_obs: int = 20,
    drug_epochs: int = 18,
    seed_idx: int = 1,
    ws: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build complete post-backbone seed bundle from a frozen backbone checkpoint (zero backbone weight updates)."""
    sb = G4.load_v2_model(ckpt_path, ds, device, ws=ws)
    model = sb["model"]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Extract FIT pure-neural hidden states (`Delta W_s = 0`)
    fit_nn = extract_pure_neural_states_and_preds(
        sb, ds, ds.fit_rna, ds.fit_priors, ds.fit_delta_protein, ds.fit_F0, ds.fit_group_ids,
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
    )
    proj_state = fit_neural_hidden_projector(
        fit_nn["u_prog"], fit_nn["emb_within"], fit_nn["samp_res"], ds.fit_group_ids
    )

    ex_cl_h = ex_cl_st = ex_cl_y = ex_cl_fn = ex_cl_dsh = ex_cl_m = None
    if md_arrays is not None and "cl_rna" in md_arrays and len(md_arrays["cl_rna"]) >= 8:
        cl_nn = extract_pure_neural_states_and_preds(
            sb, ds,
            md_arrays["cl_rna"].astype(np.float32),
            md_arrays["cl_priors"].astype(np.float32),
            md_arrays["cl_dp"].astype(np.float32),
            md_arrays["cl_F0"].astype(np.float32),
            md_arrays["cl_gids"].astype(np.int64),
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        ex_cl_h = transform_neural_hidden(
            cl_nn["u_prog"], cl_nn["emb_within"], cl_nn["samp_res"], md_arrays["cl_gids"], proj_state
        )
        ex_cl_st = (
            md_arrays["cl_study_names"].astype(str)
            if "cl_study_names" in md_arrays
            else np.array([f"CL_{int(x)}" for x in md_arrays["cl_stid"]])
        )
        ex_cl_y = md_arrays["cl_ptm"].astype(np.float32)
        ex_cl_fn = cl_nn["Fnew"]
        ex_cl_dsh = cl_nn["D_shared"]
        ex_cl_m = md_arrays["cl_mask"].astype(bool)

    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    delta_w, gate_vec, g_dsh, g_dw, loso_diag = solve_neural_hidden_loso_delta_w(
        h_fit_anc=proj_state["h_fit_anc"],
        fit_studies=ds.fit_studies,
        y_fit=ds.fit_ptm,
        f0_fit=ds.fit_F0,
        fnew_fit=fit_nn["Fnew"],
        d_shared_fit=fit_nn["D_shared"],
        fit_mask=ds.fit_mask,
        scored_tiers=ds.scored_tiers,
        scored_pids=scored_pids,
        min_obs=min_obs,
        enable_s1_sibling=True,
        extra_cl_h_anc=ex_cl_h,
        extra_cl_studies=ex_cl_st,
        extra_cl_y=ex_cl_y,
        extra_cl_fnew=ex_cl_fn,
        extra_cl_d_shared=ex_cl_dsh,
        extra_cl_mask=ex_cl_m,
        device=device,
    )

    # 2. Train Standalone ForwardDrugPerturbationHead on frozen backbone features (`requires_grad=False` on backbone!)
    drug_head = ForwardDrugPerturbationHead(
        n_kinases=len(kins_vocab),
        n_scored_sites=len(ds.scored_site_keys),
    ).to(device)
    drug_head.set_kinase_substrate_mask(kin_to_scored_mask)

    drug_train_losses: List[float] = []
    if md_arrays is not None and "pair_rna_trt" in md_arrays and len(md_arrays["pair_rna_trt"]) >= 8 and drug_epochs > 0:
        n_pr = len(md_arrays["pair_rna_trt"])
        pr_ctl = md_arrays["pair_rna_ctl"].astype(np.float32)
        pr_trt = md_arrays["pair_rna_trt"].astype(np.float32)
        pp_ctl = md_arrays["pair_priors_ctl"].astype(np.float32)
        pp_trt = md_arrays["pair_priors_trt"].astype(np.float32)
        pg_sub = md_arrays["pair_gids"].astype(np.int64)
        z_dp = np.zeros((n_pr, 9989), dtype=np.float32)
        z_f0 = np.zeros((n_pr, len(ds.scored_site_keys)), dtype=np.float32)

        ctl_nn = extract_pure_neural_states_and_preds(
            sb, ds, pr_ctl, pp_ctl, z_dp, z_f0, pg_sub,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        trt_nn = extract_pure_neural_states_and_preds(
            sb, ds, pr_trt, pp_trt, z_dp, z_f0, pg_sub,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        base_dsh_diff = torch.from_numpy((trt_nn["D_shared"] - ctl_nn["D_shared"]).astype(np.float32)).to(device)
        u_ctl_t = torch.from_numpy(ctl_nn["Usteady"].astype(np.float32)).to(device)
        clin_ctl_t = torch.from_numpy(ctl_nn["c_lineage"].astype(np.float32)).to(device)

        if model.acute_feedback_head is not None:
            with torch.no_grad():
                dr_t = torch.from_numpy(pr_trt - pr_ctl).to(device)
                dz_ac_t = (torch.matmul(dr_t, model.acute_feedback_head.w_acute) / model.acute_feedback_head.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
        else:
            dz_ac_t = torch.zeros((n_pr, 28), device=device, dtype=torch.float32)

        drug_names = md_arrays["pair_drugs"].astype(str).tolist() if "pair_drugs" in md_arrays else [""] * n_pr
        k_vecs = np.stack([encode_drug_target_vector(dn, kins_vocab) for dn in drug_names], axis=0)
        k_vec_t = torch.from_numpy(k_vecs).to(device)
        dose_t = torch.zeros((n_pr, 1), device=device, dtype=torch.float32)
        targ_t = torch.from_numpy(md_arrays["pair_dptm"].astype(np.float32)).to(device)
        mask_t = torch.from_numpy(md_arrays["pair_mask"].astype(bool)).to(device)

        opt_dh = torch.optim.AdamW(drug_head.parameters(), lr=1.5e-3, weight_decay=2e-2)
        gen = torch.Generator().manual_seed(20262200 + int(seed_idx))
        n_ep_eff = 2 if os.environ.get("EXP_SMOKE") == "1" else drug_epochs
        drug_head.train()
        for _ in range(n_ep_eff):
            perm = torch.randperm(n_pr, generator=gen)
            ep_l = 0.0
            n_st = 0
            for s0 in range(0, n_pr, 32):
                idx = perm[s0 : min(s0 + 32, n_pr)].to(device)
                m_b = mask_t.index_select(0, idx)
                if not bool(m_b.any().item()):
                    continue
                opt_dh.zero_grad(set_to_none=True)
                # 50% modality dropout on post-drug RNA so head works for BOTH forward-only and paired-RNA regimes!
                has_rna_b = (torch.rand((len(idx), 1), generator=gen).to(device) > 0.45).float()
                d_shift, _ = drug_head(
                    u_ctl_t.index_select(0, idx),
                    clin_ctl_t.index_select(0, idx),
                    k_vec_t.index_select(0, idx),
                    dose_t.index_select(0, idx),
                    sb["static_sc"],
                    delta_z_acute=dz_ac_t.index_select(0, idx),
                    has_post_rna=has_rna_b,
                )
                pred_tot = base_dsh_diff.index_select(0, idx) * has_rna_b + d_shift
                loss_dh = F.smooth_l1_loss(pred_tot[m_b], targ_t.index_select(0, idx)[m_b], beta=0.5)
                loss_dh.backward()
                torch.nn.utils.clip_grad_norm_(drug_head.parameters(), 2.0)
                opt_dh.step()
                ep_l += float(loss_dh.detach().item())
                n_st += 1
            drug_train_losses.append(round(ep_l / max(n_st, 1), 5))
    drug_head.eval()

    return {
        "base_sb": sb,
        "proj_state": proj_state,
        "delta_w": delta_w,
        "gate_vec": gate_vec,
        "gamma_nn_dsh": g_dsh,
        "gamma_nn_dw": g_dw,
        "loso_diagnostics": loso_diag,
        "drug_head": drug_head,
        "drug_train_losses": drug_train_losses,
        "kins_vocab": list(kins_vocab),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run Neural Self-LOSO Delta W_s + Standalone Drug Head on Frozen Backbone Checkpoints.")
    ap.add_argument("--ws", type=Path, default=G4._scp2000_raw_cohorts_root())
    ap.add_argument("--ckpt", action="append", required=True, help="Seed checkpoints (pass 3 paths for 3-seed ensemble)")
    ap.add_argument("--min-obs", type=int, default=20)
    ap.add_argument("--drug-epochs", type=int, default=18)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    dev_device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ds = C.load_curriculum_dataset(
        args.ws,
        C.CurriculumConfig(
            esm2_layer="L22",
            use_emb_within=True,
            vicreg_cov_mode="ema",
            enable_acute_priors=True,
            enable_lineage_film=True,
            enable_prot_stoich_split=True,
            prot_fnew_only=True,
            multidomain_mode="stage2_merge",
            enable_phase21_full_data=True,
        ),
    )
    md_arrays = ds.multidomain_pack["arrays"] if ds.multidomain_pack is not None else None

    s3_mod = G4._load_mod("_s3_p22", G4._atlas_asset_path(args.ws, "discovery/step3_paired_multiomics_anchor.py"))
    maps = s3_mod.build_site_and_kinase_maps()
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    kins = sorted([k for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_mask = np.zeros((len(kins), len(ds.scored_site_keys)), dtype=np.float32)
    for ki, kn in enumerate(kins):
        for c_ax in maps["kin_edges"][kn]:
            if 0 <= int(c_ax) < 33101:
                sk = axis_keys_33[int(c_ax)]
                if sk in scored_lookup:
                    kin_mask[ki, scored_lookup[sk]] = 1.0

    p22_seeds = []
    for idx_s, cp_str in enumerate(args.ckpt, start=1):
        p22_seeds.append(
            fit_phase22_seed_bundle(
                G4.resolve_cross_host_ckpt_path(cp_str, args.ws), ds, md_arrays, kins, kin_mask, dev_device,
                min_obs=args.min_obs, drug_epochs=args.drug_epochs, seed_idx=idx_s, ws=args.ws,
            )
        )

    b2 = ds.b2_in_scored
    yhat_p22_seeds, yhat_nn_seeds, d_p22_seeds, d_nn_seeds, fn_seeds = [], [], [], [], []
    for ps in p22_seeds:
        dev_nn = extract_pure_neural_states_and_preds(
            ps["base_sb"], ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        h_dev = transform_neural_hidden(
            dev_nn["u_prog"], dev_nn["emb_within"], dev_nn["samp_res"], ds.dev_group_ids, ps["proj_state"]
        )
        dw_dev = (h_dev @ ps["delta_w"].T) * ps["gate_vec"][None, :]
        fn_b2 = dev_nn["Fnew"][:, b2].astype(np.float64)
        dsh_b2 = dev_nn["D_shared"][:, b2].astype(np.float64)
        dw_b2 = dw_dev[:, b2].astype(np.float64)
        fn_seeds.append(fn_b2)
        d_nn_seeds.append(dsh_b2)
        d_p22_seeds.append(dsh_b2 + dw_b2)
        yhat_nn_seeds.append(fn_b2 + ps["gamma_nn_dsh"] * dsh_b2)
        yhat_p22_seeds.append(fn_b2 + ps["gamma_nn_dsh"] * dsh_b2 + ps["gamma_nn_dw"] * dw_b2)

    arms_eval = {
        "pure_neural_dWs0": {
            "yhat_b2": np.mean(yhat_nn_seeds, axis=0),
            "Fnew_b2": np.mean(fn_seeds, axis=0),
            "D_b2": np.mean(d_nn_seeds, axis=0),
            "drift_ratio": 0.25,
        },
        "phase22_neural_loso_dWs": {
            "yhat_b2": np.mean(yhat_p22_seeds, axis=0),
            "Fnew_b2": np.mean(fn_seeds, axis=0),
            "D_b2": np.mean(d_p22_seeds, axis=0),
            "drift_ratio": 0.25,
        },
    }
    score_rows, _ = C.score_dev_predictions(ds, arms_eval, root=args.ws, bootstrap_draws=(20 if os.environ.get("EXP_SMOKE") == "1" else 2000))
    C.write_tsv(args.out / "PHASE22_DEV_2000BOOT_SCORES.tsv", score_rows)
    lk = {(r["kind"], r["forecast"], r["tier"], r["arm"], r["anchor"]): r for r in score_rows}

    intra_nn = compute_within_study_intra_parent_ranking(ds, arms_eval["pure_neural_dWs0"]["D_b2"])
    intra_p22 = compute_within_study_intra_parent_ranking(ds, arms_eval["phase22_neural_loso_dWs"]["D_b2"])
    s2_p22 = compute_s2_relaxed_site_pcc(ds, arms_eval["phase22_neural_loso_dWs"]["yhat_b2"], ds.dev_F0[:, b2].astype(np.float64), min_obs=8)

    summary = {
        "n_seeds": len(p22_seeds),
        "seed_loso_diagnostics": [ps["loso_diagnostics"] for ps in p22_seeds],
        "drug_train_losses": [ps["drug_train_losses"] for ps in p22_seeds],
        "dev_comparison": {
            "pure_neural_S0_tot": lk.get(("site_pcc", "total", "S0", "pure_neural_dWs0", ""), {}).get("value"),
            "phase22_S0_tot": lk.get(("site_pcc", "total", "S0", "phase22_neural_loso_dWs", ""), {}).get("value"),
            "pure_neural_S1_tot": lk.get(("site_pcc", "total", "S1", "pure_neural_dWs0", ""), {}).get("value"),
            "phase22_S1_tot": lk.get(("site_pcc", "total", "S1", "phase22_neural_loso_dWs", ""), {}).get("value"),
            "phase22_S2_wf_ge8": s2_p22["S2_site_pcc_without_F"],
            "pure_neural_S0_intra": intra_nn["S0_intra_parent_pcc"],
            "phase22_S0_intra": intra_p22["S0_intra_parent_pcc"],
            "pure_neural_S1_intra": intra_nn["S1_intra_parent_pcc"],
            "phase22_S1_intra": intra_p22["S1_intra_parent_pcc"],
        },
    }
    (args.out / "PHASE22_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps({k: v for k, v in summary["dev_comparison"].items() if isinstance(v, (int, float)) and math.isfinite(v)}, indent=2), encoding="utf-8")
    print("DONE_PHASE22", json.dumps(summary["dev_comparison"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
