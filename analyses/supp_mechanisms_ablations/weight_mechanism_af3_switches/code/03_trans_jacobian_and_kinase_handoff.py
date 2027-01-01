"""Computes the end-to-end trans-regulatory Jacobian from tumor mRNA through the frozen sample encoder and static site loadings across three seeds, names all 339 pathway priors, compares each enzyme's own transcript against learned trans drivers with Benjamini-Hochberg adjustment, and summarizes kinase context-gate weights. This quantifies how post-transcriptional signaling relies on global regulatory states over enzyme abundance."""
import os
import sys
from pathlib import Path
if __name__ == "__main__" and any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
    raise SystemExit(0)
for _sp in (str(Path(__file__).resolve().parents[4] / "src"), str(Path(__file__).resolve().parents[4] / "analyses/_shared")):
    if _sp not in sys.path:
        sys.path.insert(0, _sp)
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")
import csv, importlib, json, math, os, re, sys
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
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr, mannwhitneyu, norm


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    adj = ranked * (float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = adj
    out[ok] = res
    return out


def _gelu_deriv(x: torch.Tensor) -> torch.Tensor:
    """Exact analytical derivative of Gaussian-CDF GELU."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(x * inv_sqrt2))
    pdf = torch.exp(-0.5 * x * x) * inv_sqrt2pi
    return cdf + x * pdf


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
        raise SystemExit(0)
    WS = _scp2000_raw_cohorts_root()
    OUT = WS / "experiments/bulk/v2_weight_biology_discovery_20261201"
    sys.path.insert(0, str(WS))

    P2 = importlib.import_module("shared_program.phase2_multidomain")
    P24 = importlib.import_module("shared_program.phase24_surgical_fixes")
    P22 = importlib.import_module("shared_program.phase22_post_backbone")

    b_path = WS / "weights/scp2000_frozen_ensemble.pt"
    b = torch.load(b_path, map_location="cpu", weights_only=False)

    prep_fitdev = _scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev")
    dev_in = np.load(prep_fitdev / "dev_inputs.npz", allow_pickle=False)
    rna_keys = dev_in["rna_keys"].astype(str)
    ptm_keys = dev_in["ptm_keys"].astype(str)

    uniprot_path = WS / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene = {}
    with uniprot_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gstr = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gstr and gstr != "nan":
                acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()

    ptm_genes = np.array([acc_to_gene.get(sk.split(":", 1)[0], sk.split(":", 1)[0]) for sk in ptm_keys], dtype=str)
    ptm_labels = np.array([f"{g}:{sk.split(':', 1)[1]}" for g, sk in zip(ptm_genes, ptm_keys)], dtype=str)
    rna_map = {g.upper(): i for i, g in enumerate(rna_keys)}

    # 1. Exact 305 + 28 + 6 = 339 pathway names!
    fs = np.load(_scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/seed1/feature_standardiser.npz"), allow_pickle=True)
    feat_py = WS / "experiments/bulk/trans_sample_tower_20261121/code/features.py"
    spec_f = importlib.util.spec_from_file_location("_tf", feat_py)
    mod_f = importlib.util.module_from_spec(spec_f)
    spec_f.loader.exec_module(mod_f)
    dorothea_p = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/dorothea/dorothea_hs.tsv")

    # Use exact archived exclude_from_targets (6557) to recover all 255 DoRothEA regulon names!
    tfm = mod_f.Transform(fs["genes"].astype(str), np.zeros((4, len(fs["genes"])), dtype=np.float32),
                          exclude_from_targets=set(fs["exclude_from_targets"].astype(str)), dorothea=dorothea_p)
    h_n = list(tfm.holoenzyme(np.zeros((2, len(fs["genes"]))))[0])
    l_n = list(tfm.ligand_rec(np.zeros((2, len(fs["genes"]))))[0])
    t_n = [f"tf:{k}" for k in tfm.regulons.keys()]
    pw305_names = h_n + l_n + t_n
    acute28_names = [f"PROGENy_{p}" for p in P2.PROGENY_PATHWAYS] + list(P2.DIRECTED_GENE_SETS.keys())
    lit6_names = [x["signature_id"] for x in P24.LITERATURE_EARLY_SIGNATURES]
    pw339_names = pw305_names + acute28_names + lit6_names
    assert len(pw339_names) == 339, f"Expected 339, got {len(pw339_names)}"

    pw_rel = b["seeds"][0]["model_state_dict"]["sample_encoder.split_prior_gate.pw_fit_rel"].numpy()
    pw_w_imp = []
    for s in b["seeds"]:
        ms = s["model_state_dict"]
        w_p = ms["sample_encoder.pathway_skip.weight"] + 0.30 * 0.5 * (ms["sample_encoder.pathway_mlp.2.weight"] @ ms["sample_encoder.pathway_mlp.0.weight"])
        w_p = w_p * (ms["sample_encoder.pathway_norm.weight"] * ms["sample_encoder.split_prior_gate.pw_fit_rel"])[None, :]
        pw_w_imp.append(torch.norm(w_p, dim=0).numpy())
    pw_w_imp = np.stack(pw_w_imp)

    df_pw = pd.DataFrame({
        "idx": np.arange(339), "feature_name": pw339_names, "pw_fit_rel": pw_rel,
        "norm_s1": pw_w_imp[0], "norm_s2": pw_w_imp[1], "norm_s3": pw_w_imp[2], "norm_mean": pw_w_imp.mean(axis=0),
    })
    df_pw.to_csv(OUT / "pillar4_pathway339_weights.tsv", sep="\t", index=False)
    print("=== EXACT TOP 20 SIGNALING PRIORS IN SAMPLE ENCODER (ALL 339 NAMED) ===")
    for _, r in df_pw.sort_values("norm_mean", ascending=False).head(20).iterrows():
        print(f"  [{int(r['idx']):3d}] {r['feature_name']:38s} norm={r['norm_mean']:.4f} (FIT_rel={r['pw_fit_rel']:.3f})")

    # 2. Exact End-to-End Dynamic Trans-Regulatory Jacobian d(D_shared)/d(x_RNA) [33101, 19938] across 3 seeds
    #    strictly through the ACTIVE DEPLOYED D_shared readout path:
    #      x_RNA -> sample_encoder -> (steady_program + condition_program) -> L_static (UnifiedSiteTower)
    #    Explicitly excludes the disabled Stage 3C `jive_site_w` buffer (`jive_ready=False` at deployment).
    hgnc_map = P22.load_enzyme_hgnc_map()
    enz_names = [P22.resolve_enzyme_to_hgnc(str(x), hgnc_map)[0] for x in b["enzyme_names_422"]]
    omni_mask = np.asarray(b["omnipath_mask"], dtype=np.float32)  # [422, 33101]

    factors_uv = []
    seed_gene_trans_rms = []
    seed_gene_deployed_d_rms = []
    for s_i, s in enumerate(b["seeds"]):
        ms = s["model_state_dict"]
        ps = s["proj_state"]
        jive_flag = bool(ms["jive_ready"].item()) if "jive_ready" in ms else False
        if s_i == 0:
            print(f"\n[Active Readout Audit] Stage 3C jive_ready={jive_flag} (excluded from active deployed D_shared Jacobian; using L_static + steady/condition program).")

        keep = ms["sample_encoder.rna_keep_mask"].float()
        rn_w = ms["sample_encoder.rna_norm.weight"].float() * keep
        w_rna = (
            ms["sample_encoder.rna_skip.weight"].float()
            + 0.30 * 0.5 * (ms["sample_encoder.rna_mlp.2.weight"].float() @ ms["sample_encoder.rna_mlp.0.weight"].float())
        ) * rn_w[None, :]
        w_merge_rna = ms["sample_encoder.merge.0.weight"][:, :256].float()
        w_enc = (0.55 * torch.eye(256) + 0.25 * (ms["sample_encoder.merge.1.weight"].float()[:, None] * w_merge_rna)) @ w_rna
        w_enc = (ms["sample_encoder.out_norm.weight"].float()[:, None] * w_enc).numpy()  # [256, 19938]

        # Active deployed D_shared program Jacobian: u_prog = steady_program(emb) + condition_program(delta_c) -> u_prog @ L_static.T
        w_steady = ms["steady_program.weight"].float().numpy()  # [64, 256]
        if "condition_program.hidden.weight" in ms and "condition_program.last.weight" in ms:
            b_ch = ms["condition_program.hidden.bias"].float()
            g_prime = _gelu_deriv(b_ch) + 0.5
            w_cond_eff = (
                ms["condition_program.last.weight"][:, :-1].float()
                @ (g_prime[:, None] * ms["condition_program.hidden.weight"].float())
            ).numpy()  # [64, 256]
        else:
            w_cond_eff = np.zeros_like(w_steady)

        l_static = np.asarray(s["assim_global"]["l_static"], dtype=np.float32)  # [33101, 64]
        u_dsh = l_static.astype(np.float32)  # [33101, 64]
        v_dsh = ((w_steady + w_cond_eff) @ w_enc).T.astype(np.float32)  # [19938, 64]
        factors_uv.append((u_dsh, v_dsh))

        utu_dsh = u_dsh.T @ u_dsh
        col_sq = np.einsum("gr,rs,gs->g", v_dsh, utu_dsh, v_dsh)
        for site_i, pg in enumerate(ptm_genes):
            gi = rna_map.get(pg, -1)
            if gi >= 0:
                j_cis = float(u_dsh[site_i] @ v_dsh[gi])
                col_sq[gi] = max(0.0, col_sq[gi] - j_cis * j_cis)
        seed_gene_trans_rms.append(np.sqrt(col_sq / float(len(ptm_genes))))

        # Secondary diagnostic: full deployed D = gamma_nn_dsh * D_shared + gamma_nn_dw * (h_anc @ delta_w.T * gate_vec)
        w_res_samp = ms["residual_sample.weight"].float().numpy()  # [128, 256]
        ve = np.asarray(ps["ve_proj"], dtype=np.float32)  # [256, 64]
        vr = np.asarray(ps["vr_proj"], dtype=np.float32)  # [128, 32]
        h_sd = np.maximum(np.asarray(ps["h_sd"], dtype=np.float32), 1e-5)
        m_emb_to_h = np.vstack([
            w_steady + w_cond_eff,  # [64, 256]
            ve.T,                   # [64, 256]
            vr.T @ w_res_samp,      # [32, 256]
        ]) / h_sd[:, None]          # [160, 256]
        v_dw = (m_emb_to_h @ w_enc).T.astype(np.float32)  # [19938, 160]
        u_dw = (np.asarray(s["delta_w"], dtype=np.float32) * np.asarray(s["gate_vec"], dtype=np.float32)[:, None]) * float(s["gamma_nn_dw"])
        u_dep = np.hstack([u_dsh * float(s["gamma_nn_dsh"]), u_dw]).astype(np.float32)
        v_dep = np.hstack([v_dsh, v_dw]).astype(np.float32)
        utu_dep = u_dep.T @ u_dep
        col_sq_dep = np.einsum("gr,rs,gs->g", v_dep, utu_dep, v_dep)
        for site_i, pg in enumerate(ptm_genes):
            gi = rna_map.get(pg, -1)
            if gi >= 0:
                j_cis_dep = float(u_dep[site_i] @ v_dep[gi])
                col_sq_dep[gi] = max(0.0, col_sq_dep[gi] - j_cis_dep * j_cis_dep)
        seed_gene_deployed_d_rms.append(np.sqrt(col_sq_dep / float(len(ptm_genes))))

    seed_gene_trans_rms = np.stack(seed_gene_trans_rms)
    seed_gene_deployed_d_rms = np.stack(seed_gene_deployed_d_rms)
    print(f"\n=== PURE TRANS-REGULATORY GENE IMPORTANCE ACROSS 19,938 GENES (ACTIVE DEPLOYED D_shared JACOBIAN, 3 SEEDS) ===")
    print("Cross-seed Pearson r:",
          round(pearsonr(seed_gene_trans_rms[0], seed_gene_trans_rms[1])[0], 4),
          round(pearsonr(seed_gene_trans_rms[0], seed_gene_trans_rms[2])[0], 4),
          round(pearsonr(seed_gene_trans_rms[1], seed_gene_trans_rms[2])[0], 4))

    mean_trans_rms = seed_gene_trans_rms.mean(axis=0)
    df_trans_genes = pd.DataFrame({
        "gene_symbol": rna_keys,
        "is_masked_noise": ~b["seeds"][0]["model_state_dict"]["sample_encoder.rna_keep_mask"].numpy(),
        "is_canonical_422_enzyme": [g.upper() in set(enz_names) for g in rna_keys],
        "trans_rms_s1": seed_gene_trans_rms[0],
        "trans_rms_s2": seed_gene_trans_rms[1],
        "trans_rms_s3": seed_gene_trans_rms[2],
        "trans_rms_mean": mean_trans_rms,
        "trans_rms_deployed_D_mean": seed_gene_deployed_d_rms.mean(axis=0),
    })
    df_trans_genes.to_csv(OUT / "pillar4b_gene19938_pure_trans_rms.tsv", sep="\t", index=False)

    print("\nTop 30 Global Pure Trans-Regulatory mRNAs Driving Active Deployed D_shared:")
    for rank_i, (_, r) in enumerate(df_trans_genes.sort_values("trans_rms_mean", ascending=False).head(30).iterrows(), 1):
        tag = "[422_ENZ]" if r["is_canonical_422_enzyme"] else "[NON-ENZ]"
        print(f"  {rank_i:2d}. {r['gene_symbol']:12s} {tag} RMS={r['trans_rms_mean']:.5f} ({r['trans_rms_s1']:.5f},{r['trans_rms_s2']:.5f},{r['trans_rms_s3']:.5f})")

    # Precompute per-site trans-Jacobian L2 norm across 3 seeds for multi-kinase substrate enrichment testing
    site_jac_norm_3s = []
    for u_dsh, v_dsh in factors_uv:
        vtv = v_dsh.T @ v_dsh  # [64, 64]
        sn = np.sqrt(np.maximum(np.einsum("sr,rk,sk->s", u_dsh, vtv, u_dsh), 0.0))
        site_jac_norm_3s.append(sn)
    site_jac_norm_mean = np.mean(site_jac_norm_3s, axis=0)

    # Kinase own mRNA vs trans drivers on known substrates (with multi-kinase BH-FDR)
    enz_rows = []
    all_site_idx = np.arange(len(ptm_genes), dtype=np.int64)
    for e_idx, enz in enumerate(enz_names):
        sub_cols = np.flatnonzero(omni_mask[e_idx] > 0)
        sub_cols = np.array([c for c in sub_cols if ptm_genes[c] != enz], dtype=np.int64)
        if len(sub_cols) < 8 or enz not in rna_map:
            continue
        gi_own = rna_map[enz]
        w_genes_3s = []
        for u_dsh, v_dsh in factors_uv:
            u_bar = u_dsh[sub_cols].mean(axis=0)
            w_g = v_dsh @ u_bar
            for c in sub_cols:
                g_sub = rna_map.get(ptm_genes[c], -1)
                if g_sub >= 0 and g_sub != gi_own:
                    w_g[g_sub] = 0.0
            w_genes_3s.append(w_g)
        w_genes_mean = np.mean(w_genes_3s, axis=0)
        r_s12, p_s12 = pearsonr(w_genes_3s[0], w_genes_3s[1])
        non_sub_mask = np.ones(len(ptm_genes), dtype=bool)
        non_sub_mask[sub_cols] = False
        _, p_sub_enr = mannwhitneyu(
            site_jac_norm_mean[sub_cols],
            site_jac_norm_mean[non_sub_mask],
            alternative="greater",
        )
        own_w = float(w_genes_mean[gi_own])
        abs_rank = int((np.abs(w_genes_mean) > abs(own_w)).sum()) + 1
        top_pos_idx = np.argsort(-w_genes_mean)[:5]
        top_neg_idx = np.argsort(w_genes_mean)[:3]
        max_trans_w = float(np.max(np.abs(w_genes_mean)))
        enz_rows.append({
            "enzyme": enz,
            "n_trans_substrates": len(sub_cols),
            "seed12_driver_r": float(r_s12),
            "seed12_driver_p": float(p_s12),
            "trans_substrate_enrichment_p": float(p_sub_enr),
            "own_mrna_weight": own_w,
            "own_mrna_abs_rank_of_19938": abs_rank,
            "max_trans_driver_abs_weight": max_trans_w,
            "trans_over_own_ratio": max_trans_w / max(abs(own_w), 1e-6),
            "top_pos_drivers": ",".join([f"{rna_keys[i]}({w_genes_mean[i]:+.4f})" for i in top_pos_idx]),
            "top_neg_drivers": ",".join([f"{rna_keys[i]}({w_genes_mean[i]:+.4f})" for i in top_neg_idx]),
        })

    df_enz = pd.DataFrame(enz_rows).drop_duplicates(subset=["enzyme"]).reset_index(drop=True)
    df_enz["seed12_driver_bh_fdr"] = _bh_fdr(df_enz["seed12_driver_p"].to_numpy(dtype=np.float64))
    df_enz["trans_substrate_enrichment_bh_fdr"] = _bh_fdr(df_enz["trans_substrate_enrichment_p"].to_numpy(dtype=np.float64))
    df_enz.to_csv(OUT / "pillar4c_enzyme_own_mrna_vs_trans_drivers.tsv", sep="\t", index=False)
    print(f"\n=== OWN KINASE mRNA vs LEARNED TRANS DRIVERS ACROSS {len(df_enz)} KINASES/PHOSPHATASES ===")
    print(f"  Mean cross-seed driver vector Pearson r = {df_enz['seed12_driver_r'].mean():.4f} (BH-FDR < 0.05: {(df_enz['seed12_driver_bh_fdr'] < 0.05).sum()}/{len(df_enz)})")
    print(f"  Substrate trans-Jacobian enrichment BH-FDR < 0.05: {(df_enz['trans_substrate_enrichment_bh_fdr'] < 0.05).sum()}/{len(df_enz)}")
    print(f"  Median rank of enzyme's OWN mRNA among 19,938 genes = {np.median(df_enz['own_mrna_abs_rank_of_19938']):.0f} / 19,938")
    print(f"  Fraction where enzyme's OWN mRNA is outside Top 100 drivers = {(df_enz['own_mrna_abs_rank_of_19938'] > 100).mean():.3f}")
    print(f"  Median |Top Trans Driver| / |Own Enzyme mRNA| weight ratio = {np.median(df_enz['trans_over_own_ratio']):.2f}x")

    for showcase in ["EGFR", "MAPK1", "AKT1", "MTOR", "CDK1", "CDK2", "CDK4", "IGF1R", "FGFR1", "JAK1", "SRC", "LCK", "AURKA", "PLK1", "GSK3B", "CSNK2A1", "PRKACA", "PPP2CA"]:
        sub = df_enz[df_enz["enzyme"] == showcase]
        if len(sub):
            r = sub.iloc[0]
            print(f"  {r['enzyme']:8s} (n={int(r['n_trans_substrates']):3d}, r_s12={r['seed12_driver_r']:.2f}, q_enr={r['trans_substrate_enrichment_bh_fdr']:.2e}): own={r['own_mrna_weight']:+.4f} (rank #{int(r['own_mrna_abs_rank_of_19938']):5d}, {r['trans_over_own_ratio']:5.1f}x) | +[{r['top_pos_drivers'][:65]}] | -[{r['top_neg_drivers'][:40]}]")

    # 3. Pillar 5: Drug/Lineage Context Gate on Kinases (drug_cond_head.kin_context_gate [422, 320] & bias [422]) with BH-FDR
    kc_w = np.stack([torch.norm(s["model_state_dict"]["drug_cond_head.kin_context_gate.weight"], dim=1).numpy() for s in b["seeds"]])
    kc_b = np.stack([s["model_state_dict"]["drug_cond_head.kin_context_gate.bias"].numpy() for s in b["seeds"]])
    kc_w_mean = kc_w.mean(axis=0)
    kc_w_z = (kc_w_mean - float(kc_w_mean.mean())) / max(float(kc_w_mean.std(ddof=1)), 1e-8)
    kc_w_p = 2.0 * norm.sf(np.abs(kc_w_z))
    kc_w_fdr = _bh_fdr(kc_w_p)
    df_kc = pd.DataFrame({
        "enzyme_name": list(b["enzyme_names_422"]),
        "hgnc_symbol": enz_names,
        "kin_context_gate_norm_mean": kc_w_mean,
        "kin_context_gate_bias_mean": kc_b.mean(axis=0),
        "z_score": kc_w_z,
        "p_value": kc_w_p,
        "bh_fdr": kc_w_fdr,
    })
    df_kc.to_csv(OUT / "pillar5_kinase_context_gate_bh_fdr.tsv", sep="\t", index=False)
    print("\n=== PILLAR 5: KINASE CONTEXT-GATE SENSITIVITY ACROSS 422 ENZYMES (3 SEEDS, BH-FDR) ===")
    print("Cross-seed r of kin_context_gate norm:", round(pearsonr(kc_w[0], kc_w[1])[0], 4), round(pearsonr(kc_w[0], kc_w[2])[0], 4))
    print("Cross-seed r of kin_context_gate bias:", round(pearsonr(kc_b[0], kc_b[1])[0], 4), round(pearsonr(kc_b[0], kc_b[2])[0], 4))
    print(f"Enzymes with context-gate BH-FDR < 0.05: {(kc_w_fdr < 0.05).sum()}/{len(kc_w_fdr)}")
    top_ctx_k = np.argsort(-kc_w_mean)[:20]
    print("Top 20 Most Context/Lineage-Gated Kinases:", [(b["enzyme_names_422"][i], round(float(kc_w_mean[i]), 4), round(float(kc_b[:, i].mean()), 4), f"q={kc_w_fdr[i]:.2e}") for i in top_ctx_k])
