"""Evaluates condition-varying three-layer FiLM modulation across lineage centroid vectors for 33,101 human phosphosites across three seeds, saving per-site rewiring magnitudes and testing cross-seed reproducibility. In held-out CPTAC tumors, compares rewiring strength against cross-cancer trans-driver rotation residualized on signal-to-noise ratio. This assesses whether lineage-conditioned parameters capture context-dependent rewiring of upstream signaling drivers across tumor types."""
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
import csv, dataclasses, importlib, json, math, os, re, sys, time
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
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr, mannwhitneyu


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


@torch.no_grad()
def compute_condition_varying_film_rewiring(ws: Path, bundle: dict, dev: torch.device) -> dict:
    """Evaluate 3-layer FiLM rewiring across condition-varying (gamma(c), beta(c)) outputs on FIT lineage states.

    Computes condition-varying per-site loading deviation RMS across all FIT study lineage centroids:
      rewiring(s) = sqrt(mean_k ||L_cond(s, c_k) - mean_k L_cond(s, c_k)||_2^2)
    Any constant site offset (including `base_cond_sc` and `fit_delta_l_mean`) cancels out identically to 0.
    """
    from shared_program.switches import load_esm2_midlayer_features
    C_mod = importlib.import_module("shared_program.curriculum")

    ds = C_mod.load_curriculum_dataset(
        ws,
        C_mod.CurriculumConfig(
            esm2_layer="L22",
            use_emb_within=True,
            vicreg_cov_mode="ema",
            enable_acute_priors=True,
            enable_lineage_film=True,
            enable_prot_stoich_split=True,
            prot_fnew_only=True,
            ptm_batch_size=0,
            multidomain_mode="none",
            enable_phase21_full_data=False,
        ),
    )
    pack = C_mod.ParentBucketPack(
        torch.from_numpy(ds.catalogue_parent_ids), ds.geometry_pairs, ds.geometry_distances
    ).to(dev)
    cond_pack = C_mod.ParentBucketPack(
        torch.from_numpy(ds.cond_parent_ids), ds.cond_geometry_pairs, ds.cond_geometry_distances
    ).to(dev)
    sc_idx_t = torch.from_numpy(ds.scored_site_indices).to(dev)
    cond_pos_t = torch.from_numpy(ds.cond_scored_positions).to(dev)
    cond_full_t = torch.from_numpy(ds.cond_full_indices).to(dev)

    fit_obs_cols = np.flatnonzero(ds.fit_mask.any(axis=0))
    fit_cat_idx = ds.scored_site_indices[fit_obs_cols]
    esm2_z_np, _, _ = load_esm2_midlayer_features(
        ws, C_mod.CurriculumConfig().esm2_cache_dir, "L22", fit_cat_idx, ds.catalogue_parent_ids
    )
    non_esm_loc_t = torch.from_numpy(ds.local_site_feat[:, :501].copy()).to(dev)
    non_esm_int_t = torch.from_numpy(ds.intra_site_feat[:, :501].copy()).to(dev)
    esm2_z_t = torch.from_numpy(esm2_z_np).to(dev)
    pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(dev)
    r_fit_t = torch.from_numpy(ds.fit_rna).to(dev)
    p_fit_t = torch.from_numpy(ds.fit_priors).to(dev)
    fit_studies = np.asarray(ds.fit_studies).astype(str)
    uniq_fit_studies = sorted(np.unique(fit_studies).tolist())

    cfg_fields = {f.name for f in dataclasses.fields(C_mod.CurriculumConfig)}
    dl_var_norms = []
    ls_norms = []
    gamma_stds = []
    beta_stds = []
    n_conds_used = 0

    for si, s in enumerate(bundle["seeds"]):
        ms = s["model_state_dict"]
        cfg_raw = s["config_dict"]
        cfg_kw = {k: v for k, v in cfg_raw.items() if k in cfg_fields}
        cfg = C_mod.CurriculumConfig(**cfg_kw)
        if any(k.startswith("sample_encoder.split_prior_gate.") for k in ms) and not cfg.split_prior_gated:
            cfg = dataclasses.replace(cfg, split_prior_gated=True)

        model = C_mod.BatchedSharedProgram(
            ds.fit_rna.shape[1],
            ds.fit_priors.shape[1],
            ds.local_site_feat.shape[1],
            ds.intra_site_feat.shape[1],
            ds.parent_ctx_feat.shape[1],
            config=cfg,
            n_scored_sites=len(ds.scored_site_keys),
        ).to(dev)
        model.load_state_dict(ms, strict=True)
        model.eval()

        if model.site_tower.esm2_adapter is not None:
            loc_t, int_t, _ = model.site_tower.esm2_adapter(
                non_esm_loc_t, non_esm_int_t, esm2_z_t, pack.parent_ids, pack.parent_counts, pack.parent_multi
            )
        else:
            loc_t = torch.from_numpy(ds.local_site_feat).to(dev)
            int_t = torch.from_numpy(ds.intra_site_feat).to(dev)
        shallow_full = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack.parent_ids)
        shallow_c = shallow_full.index_select(0, cond_full_t)

        # Build condition-varying c_film lineage probe vectors across FIT study centroids
        eff_p_fit = model.augment_priors(r_fit_t, p_fit_t)
        if model.lineage_encoder is not None:
            c_fit_all = model.lineage_encoder(
                r_fit_t, eff_p_fit, ref_fit_rna=r_fit_t, ref_fit_full_priors=eff_p_fit, group_ids=None, deterministic=True
            )
        else:
            c_fit_all = model.sample_encoder.encode_raw(r_fit_t, eff_p_fit, deterministic=True)
            c_fit_all = c_fit_all - c_fit_all.mean(dim=0, keepdim=True)

        c_list = []
        for st_name in uniq_fit_studies:
            sel_st = np.flatnonzero(fit_studies == st_name)
            if len(sel_st) >= 3:
                idx_t = torch.from_numpy(sel_st).to(dev)
                c_list.append(c_fit_all.index_select(0, idx_t).mean(dim=0))
        c_probe = torch.stack(c_list, dim=0) if len(c_list) >= 4 else c_fit_all[: min(32, len(c_fit_all))]
        n_conds_used = int(c_probe.shape[0])

        # Record across-condition gamma/beta variation for all 3 FiLM layers (film1, film2, film3)
        g_sd_seed, b_sd_seed = [], []
        for fl in (model.site_tower.film1, model.site_tower.film2, model.site_tower.film3):
            g_c, b_c = fl.modulation(c_probe)
            g_sd_seed.append(float(g_c.float().std(dim=0).mean().item()))
            b_sd_seed.append(float(b_c.float().std(dim=0).mean().item()))
        gamma_stds.append(g_sd_seed)
        beta_stds.append(b_sd_seed)

        # Evaluate full 3-layer FiLM-modulated conditional loadings L_cond(s, c_k) across all M lineage conditions
        l_cond_parts = []
        film_chunk = 8 if dev.type == "cuda" else 4
        for s0 in range(0, n_conds_used, film_chunk):
            cf_sub = c_probe[s0 : min(s0 + film_chunk, n_conds_used)]
            h_in = shallow_c.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
            h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True, collect_stats=False)
            h2 = model.site_tower.attention.forward_all_sites(h1, cond_pack, query_positions=cond_pos_t)
            h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True, collect_stats=False)
            l_c, _ = model.site_tower.film3(
                model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True, collect_stats=False
            )
            l_cond_parts.append(l_c.float().cpu())
        l_cond_all = torch.cat(l_cond_parts, dim=0)  # [M, 33101, 64]

        # Condition-varying per-site FiLM rewiring RMS: constant offsets (base_cond_sc, fit_delta_l_mean) cancel identically!
        dl_centered = l_cond_all - l_cond_all.mean(dim=0, keepdim=True)
        site_var_rms = dl_centered.square().sum(dim=-1).mean(dim=0).sqrt().numpy().astype(np.float32)
        dl_var_norms.append(site_var_rms)
        ls_norms.append(np.linalg.norm(s["assim_global"]["l_static"], axis=1).astype(np.float32))

        del model, loc_t, int_t, shallow_full, shallow_c, c_fit_all, l_cond_all
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "dl_norms": np.stack(dl_var_norms),
        "ls_norms": np.stack(ls_norms),
        "gamma_stds": np.asarray(gamma_stds, dtype=np.float32),
        "beta_stds": np.asarray(beta_stds, dtype=np.float32),
        "n_conditions": int(n_conds_used),
    }

if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
        raise SystemExit(0)
    t0 = time.time()
    WS = _scp2000_raw_cohorts_root()
    OUT = WS / "experiments/bulk/v2_weight_biology_discovery_20261201"
    sys.path.insert(0, str(WS))

    C = importlib.import_module("shared_program.curriculum")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    b_path = WS / "weights/scp2000_frozen_ensemble.pt"
    b = torch.load(b_path, map_location="cpu", weights_only=False)

    prep_base = _scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1")
    stat = dict(np.load(prep_base / "prepare-static/static_inputs.npz", allow_pickle=False))
    fit_in = dict(np.load(prep_base / "prepare-fitdev/fit_inputs.npz", allow_pickle=False))
    pp = dict(np.load(_scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz"), allow_pickle=False))

    uniprot_path = WS / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene = {}
    with uniprot_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    cat_keys = stat["site_keys"].astype(str)
    cat_pids = stat["parent_ids"].astype(np.int64)
    scored_keys = fit_in["ptm_keys"].astype(str)
    cat_lookup = {k: i for i, k in enumerate(cat_keys)}
    scored_site_indices = np.array([cat_lookup[k] for k in scored_keys], dtype=np.int64)
    scored_genes = np.array([acc_to_gene.get(k.split(":")[0], k.split(":")[0]) for k in scored_keys], dtype=str)
    scored_labels = np.array([f"{g}:{k.split(':')[1]}" for g, k in zip(scored_genes, scored_keys)], dtype=str)

    # Evaluate true condition-varying 3-layer FiLM rewiring across condition-varying gamma(c)/beta(c) outputs
    # (NOT constant fit_delta_l_mean which is a static mean offset subtracted at inference!).
    film_res = compute_condition_varying_film_rewiring(WS, b, device)
    dl_norms = film_res["dl_norms"]
    ls_norms = film_res["ls_norms"]
    np.savez_compressed(
        OUT / "pillar5_film_condition_varying_33101.npz",
        dl_norms=dl_norms,
        ls_norms=ls_norms,
        gamma_stds=film_res["gamma_stds"],
        beta_stds=film_res["beta_stds"],
        n_conditions=np.array([film_res["n_conditions"]], dtype=np.int64),
    )

    print(f"=== PILLAR 5: 3-LAYER CONDITION-VARYING FiLM gamma/beta MODULATION ACROSS {film_res['n_conditions']} LINEAGE STATES (3 SEEDS) ===")
    for si in range(len(b["seeds"])):
        gs, bs = film_res["gamma_stds"][si], film_res["beta_stds"][si]
        print(
            f"  Seed {si+1}: std_c(gamma)=({gs[0]:.4f}, {gs[1]:.4f}, {gs[2]:.4f}), "
            f"std_c(beta)=({bs[0]:.4f}, {bs[1]:.4f}, {bs[2]:.4f}), "
            f"mean_site_FiLM_var_RMS={float(dl_norms[si].mean()):.4f}"
        )

    print("Cross-seed r of condition-varying per-site FiLM rewiring RMS(Delta_L(c) - mean_c Delta_L(c)):",
          round(pearsonr(dl_norms[0], dl_norms[1])[0], 4),
          round(pearsonr(dl_norms[0], dl_norms[2])[0], 4),
          round(pearsonr(dl_norms[1], dl_norms[2])[0], 4))
    print("Cross-seed r of per-site ||L_static||:",
          round(pearsonr(ls_norms[0], ls_norms[1])[0], 4),
          round(pearsonr(ls_norms[0], ls_norms[2])[0], 4),
          round(pearsonr(ls_norms[1], ls_norms[2])[0], 4))

    rel_film = dl_norms.mean(axis=0) / np.maximum(ls_norms.mean(axis=0), 0.15)
    top_film = np.argsort(-rel_film)[:25]
    print("\nTop 25 Condition-Varying Lineage-FiLM Rewired Human Phosphosites (RMS_c(Delta_L) / ||L_static||):")
    for idx in top_film:
        print(f"  {scored_labels[idx]:18s}: rel_FiLM={rel_film[idx]:.4f} (RMS_c(dL)={dl_norms[:, idx].mean():.4f}, ||L_stat||={ls_norms[:, idx].mean():.4f})")

    # Validate in Held-Out VAL 793: do high-FiLM-rewired sites show stronger cross-cancer-lineage trans-driver rotation than low-FiLM sites?
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_y = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y), val_y, np.nan)

    # Top 16 global RNA PCs in VAL 793 (within-study centered) to measure trans-driver profile vector per cancer study!
    rna_ws = val_rna.copy()
    for s in np.unique(val_st):
        sel = val_st == s
        rna_ws[sel] -= rna_ws[sel].mean(axis=0, keepdims=True)
    u_v, s_v, _ = np.linalg.svd(rna_ws, full_matrices=False)
    z16 = u_v[:, :16]  # [793, 16] unit-orthogonal patient state axes

    # For each site observed in >=4 cancer studies (with >=25 patients per study), compute study-specific correlation vector v_{site, study} in R^16,
    # and measure mean pairwise (1 - cosine(v_{site, studyA}, v_{site, studyB})) = Cross-Lineage Regulatory Rotation in Real MS!
    big_studies = [s for s in np.unique(val_st) if (val_st == s).sum() >= 45]
    print("\nLarge VAL 793 cancer cohorts (>=45 tumors):", [(s, int((val_st == s).sum())) for s in big_studies])

    rot_scores = np.full(len(scored_keys), np.nan, dtype=np.float32)
    within_r2 = np.full(len(scored_keys), np.nan, dtype=np.float32)

    for j in range(len(scored_keys)):
        vecs = []
        r2s = []
        for s in big_studies:
            sel = (val_st == s) & np.isfinite(val_y[:, j])
            if sel.sum() >= 30:
                yv = val_y[sel, j] - val_y[sel, j].mean()
                yn = np.linalg.norm(yv)
                if yn > 1e-6:
                    zv = z16[sel] - z16[sel].mean(axis=0, keepdims=True)
                    # correlation vector with 16 state axes
                    zn = np.maximum(np.linalg.norm(zv, axis=0), 1e-6)
                    cv = (zv.T @ yv) / (zn * yn)
                    cn = np.linalg.norm(cv)
                    if cn > 0.22:  # require meaningful within-study signal so rotation isn't pure noise!
                        vecs.append(cv / cn)
                        r2s.append(cn * cn)
        if len(vecs) >= 4:
            vmat = np.stack(vecs)
            cmat = vmat @ vmat.T
            iu = np.triu_indices(len(vecs), k=1)
            rot_scores[j] = float(1.0 - cmat[iu].mean())  # 0 = identical upstream drivers across cancers; >1 = flipped drivers!
            within_r2[j] = float(np.mean(r2s))

    elig_rot = np.isfinite(rot_scores)
    # Match within_r2 (signal-to-noise!) by regressing out within_r2 or comparing within signal-matched bins!
    ok_idx = np.flatnonzero(elig_rot)
    # Residualize rot_scores on within_r2 so SNR cannot confound!
    x_snr = within_r2[ok_idx]
    y_rot = rot_scores[ok_idx]
    b_snr = np.polyfit(x_snr, y_rot, 1)
    rot_snr_adj = y_rot - np.polyval(b_snr, x_snr)
    film_sub = dl_norms.mean(axis=0)[ok_idx]

    r_film_rot, p_film_rot = spearmanr(film_sub, rot_snr_adj)
    q_hi = film_sub >= np.percentile(film_sub, 80)
    q_lo = film_sub <= np.percentile(film_sub, 20)
    p_mwu_rot = mannwhitneyu(rot_scores[ok_idx][q_hi], rot_scores[ok_idx][q_lo], alternative="greater")[1]
    p_mwu_adj = mannwhitneyu(rot_snr_adj[q_hi], rot_snr_adj[q_lo], alternative="greater")[1]
    fdr_rot = _bh_fdr(np.array([p_film_rot, p_mwu_rot, p_mwu_adj], dtype=np.float64))
    print(f"Evaluated {len(ok_idx)} signal-bearing sites across {len(big_studies)} held-out cancer lineages in VAL 793:")
    print(f"  Condition-varying FiLM RMS_c(Delta_L) vs SNR-adjusted Cross-Lineage Driver Rotation: Spearman rho = {r_film_rot:+.4f} (P = {p_film_rot:.2e}, BH-FDR = {fdr_rot[0]:.2e})")
    print(f"  Top 20% FiLM-Rewired Sites raw rotation = {rot_scores[ok_idx][q_hi].mean():.4f} vs Bottom 20% Static Sites = {rot_scores[ok_idx][q_lo].mean():.4f} (MWU P = {p_mwu_rot:.2e}, SNR-adj MWU P = {p_mwu_adj:.2e}, BH-FDR = {fdr_rot[2]:.2e})")
