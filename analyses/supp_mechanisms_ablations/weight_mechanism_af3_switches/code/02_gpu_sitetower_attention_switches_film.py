"""Runs three-seed forward inference through the frozen site tower using standardized sequence, AlphaFold structural, and mid-layer protein language model features to extract four-head intra-protein attention and pairwise embedding cosines, saving top long-range contact and antagonistic pairs. This reveals whether learned attention captures three-dimensional allosteric coupling and mutually exclusive phosphorylation switches on shared protein scaffolds."""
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
import csv, importlib, json, math, os, re, sys, time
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, pearsonr


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
        raise SystemExit(0)
    t0 = time.time()
    WS = _scp2000_raw_cohorts_root()
    OUT = WS / "experiments/bulk/v2_weight_biology_discovery_20261201"
    sys.path.insert(0, str(WS))

    C = importlib.import_module("shared_program.curriculum")
    BP = importlib.import_module("shared_program.biological_prior")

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
            gstr = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gstr and gstr != "nan":
                acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()

    cat_keys = stat["site_keys"].astype(str)
    cat_pids = stat["parent_ids"].astype(np.int64)
    parent_accs = pp["parent_keys"].astype(str)
    parent_genes = np.array([acc_to_gene.get(a, a) for a in parent_accs], dtype=str)

    res_types = np.empty(len(cat_keys), dtype="<U1")
    res_pos = np.zeros(len(cat_keys), dtype=np.int32)
    is_single_res = np.zeros(len(cat_keys), dtype=bool)
    site_gene_labels = np.empty(len(cat_keys), dtype="<U28")
    rx_single = re.compile(r"^([STY])(\d+)$")
    rx_first = re.compile(r"([STY])(\d+)")
    for i, sk in enumerate(cat_keys):
        acc, rpart = sk.split(":", 1)
        g = acc_to_gene.get(acc, acc)
        site_gene_labels[i] = f"{g}:{rpart}"
        m1 = rx_single.match(rpart)
        if m1:
            res_types[i] = m1.group(1)
            res_pos[i] = int(m1.group(2))
            is_single_res[i] = True
        else:
            m2 = rx_first.search(rpart)
            res_types[i] = m2.group(1) if m2 else "S"
            res_pos[i] = int(m2.group(2)) if m2 else 0

    rna_keys = fit_in["rna_keys"].astype(str)
    scored_keys = fit_in["ptm_keys"].astype(str)
    cat_lookup = {k: i for i, k in enumerate(cat_keys)}
    scored_site_indices = np.array([cat_lookup[k] for k in scored_keys], dtype=np.int64)
    in_scored_set = np.zeros(len(cat_keys), dtype=bool)
    in_scored_set[scored_site_indices] = True

    # Build exact standardized site features & ESM-2 L22 mid-layer features
    s_ctx = C._fit_standardize(stat["site_context"], scale_factor=0.8)[0]
    m_llr = C._fit_standardize(stat["masked_llr"], scale_factor=0.9)[0]
    k_404 = C._fit_standardize(stat["kinase404"], scale_factor=1.2)[0]
    af_27 = C._fit_standardize(stat["af27"], scale_factor=0.9)[0]
    esm_r = C._fit_standardize(stat["esm2"], scale_factor=0.25)[0]

    p_cnts = np.maximum(np.bincount(cat_pids, minlength=9989), 1)[:, None].astype(np.float32)
    loc_small = np.hstack([s_ctx, m_llr, k_404, af_27, esm_r * 0.8]).astype(np.float32)
    p_loc_sum = np.zeros((9989, loc_small.shape[1]), dtype=np.float32)
    np.add.at(p_loc_sum, cat_pids, loc_small)
    intra_site_feat = (loc_small - (p_loc_sum / p_cnts)[cat_pids]).astype(np.float32)
    single_site_p = np.bincount(cat_pids, minlength=9989) <= 1
    intra_site_feat[single_site_p[cat_pids]] = 0.0

    non_esm_local = np.hstack([s_ctx, m_llr, k_404, af_27]).astype(np.float32)
    non_esm_intra = intra_site_feat[:, :501].copy()

    fit_obs_cols = np.flatnonzero(fit_in["ptm_mask"].any(axis=0))
    fit_site_cat_idx = np.array([cat_lookup[k] for k in scored_keys[fit_obs_cols]], dtype=np.int64)
    esm2_mid_z, _, _ = C.load_esm2_midlayer_features(
        WS, "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M", "L22", fit_site_cat_idx, cat_pids
    )

    raw_dp_fit, global_coef, fref = C._predict_rna_proteins(WS, fit_in["rna"].astype(np.float32), rna_keys)
    u_r128, _, _ = C._deterministic_svd_lowrank(torch.from_numpy(fit_in["rna"].astype(np.float32)), q=128, niter=4, seed=20261125)
    z_fit128 = u_r128.numpy()
    rna_gene_map = {g.upper(): i for i, g in enumerate(rna_keys)}
    parent_gene_idx = np.array([rna_gene_map.get(g, -1) for g in parent_genes], dtype=np.int64)
    p_rna_sig = np.zeros((9989, 128), dtype=np.float32)
    ok_g = parent_gene_idx >= 0
    g_mat = fit_in["rna"][:, parent_gene_idx[ok_g]].astype(np.float32)
    g_mat = (g_mat - g_mat.mean(0, keepdims=True)) / np.maximum(g_mat.std(0, keepdims=True), 1e-5)
    p_rna_sig[ok_g] = (g_mat.T @ z_fit128) / math.sqrt(len(fit_in["rna"]))
    dp_std = (raw_dp_fit - raw_dp_fit.mean(0, keepdims=True)) / np.maximum(raw_dp_fit.std(0, keepdims=True), 1e-5)
    p_prot_sig = ((dp_std.T @ z_fit128) / math.sqrt(len(fit_in["rna"]))).astype(np.float32)
    tcols = fref["teacher_columns"].astype(np.int64)
    p_gcoef = np.zeros((9989, global_coef.shape[1]), dtype=np.float32)
    ok_t = tcols >= 0
    p_gcoef[ok_t] = global_coef[tcols[ok_t]]
    _, _, v_gc = C._deterministic_svd_lowrank(torch.from_numpy(p_gcoef), q=128, niter=3, seed=20261126)
    p_gcoef128 = (p_gcoef @ v_gc.numpy()).astype(np.float32)

    corum_path = _scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt")
    complexes, _ = BP._corum_memberships(corum_path.read_bytes(), rna_keys)
    c_full = np.zeros((9989, len(complexes)), dtype=np.float32)
    g2p = {}
    for pi, gi in enumerate(parent_gene_idx.tolist()):
        if gi >= 0:
            g2p.setdefault(gi, []).append(pi)
    for ci, cx in enumerate(complexes):
        for x in cx.columns:
            for pi in g2p.get(int(x), ()):
                c_full[pi, ci] = 1.0
    _, _, v_co = C._deterministic_svd_lowrank(torch.from_numpy(c_full), q=64, niter=3, seed=20261127)
    p_corum = (c_full @ v_co.numpy()).astype(np.float32)

    parent_ctx_feat = np.hstack([
        C._fit_standardize(pp["parent_pool_mean"], scale_factor=0.22)[0],
        C._fit_standardize(pp["parent_pool_std"], scale_factor=0.22)[0],
        C._fit_standardize(p_rna_sig, scale_factor=0.65)[0],
        C._fit_standardize(p_prot_sig, scale_factor=0.85)[0],
        C._fit_standardize(p_gcoef128, scale_factor=0.55)[0],
        C._fit_standardize(p_corum, scale_factor=0.35)[0],
    ]).astype(np.float32)

    gp_raw = stat["geometry_pair_keys"].astype(np.int64)
    gd_raw = stat["geometry_pair_distances"].astype(np.float32)
    u_all = gp_raw // 133113
    v_all = gp_raw % 133113
    geom_pairs = np.column_stack([u_all, v_all]).astype(np.int64)

    pack = C.ParentBucketPack(torch.from_numpy(cat_pids), geom_pairs, gd_raw).to(device)
    t_n_loc = torch.from_numpy(non_esm_local).to(device)
    t_n_int = torch.from_numpy(non_esm_intra).to(device)
    t_esm_z = torch.from_numpy(esm2_mid_z).to(device)
    t_pctx = torch.from_numpy(parent_ctx_feat).to(device)
    print(f"Prepared features in {time.time()-t0:.1f}s on {device}")

    # Pre-build vectorized intra-parent index arrays on GPU/CPU!
    order_p = np.argsort(cat_pids, kind="stable")
    u_pids, counts_p = np.unique(cat_pids[order_p], return_counts=True)
    parent_groups = np.split(order_p, np.cumsum(counts_p)[:-1])
    elig_groups = [(int(pid), grp) for pid, grp in zip(u_pids, parent_groups) if 2 <= len(grp) <= 64]

    # Sparse lookup of 3D distances
    from scipy.sparse import coo_matrix
    valid_g = u_all != v_all
    sp_dist_csr = coo_matrix((gd_raw[valid_g], (u_all[valid_g], v_all[valid_g])), shape=(133113, 133113)).tocsr()

    dir_pid, dir_ia, dir_ib, dir_ng, dir_3d = [], [], [], [], []
    undir_pid, undir_ia, undir_ib, undir_ng, undir_3d = [], [], [], [], []
    group_dmat_list = []

    for pid, grp in elig_groups:
        ng = len(grp)
        sub_d = sp_dist_csr[grp][:, grp].toarray().astype(np.float32)
        # Note: 0 in csr off-diagonal means missing (>=12A), except exact 0 if same coordinate
        dmat = np.where(sub_d > 0, sub_d, np.nan)
        np.fill_diagonal(dmat, 0.0)
        group_dmat_list.append(dmat)

        rr, cc = np.where(~np.eye(ng, dtype=bool))
        dir_pid.append(np.full(len(rr), pid, dtype=np.int32))
        dir_ia.append(grp[rr])
        dir_ib.append(grp[cc])
        dir_ng.append(np.full(len(rr), ng, dtype=np.int32))
        dir_3d.append(dmat[rr, cc])

        ur, uc = np.triu_indices(ng, k=1)
        undir_pid.append(np.full(len(ur), pid, dtype=np.int32))
        undir_ia.append(grp[ur])
        undir_ib.append(grp[uc])
        undir_ng.append(np.full(len(ur), ng, dtype=np.int32))
        undir_3d.append(dmat[ur, uc])

    dir_pid = np.concatenate(dir_pid)
    dir_ia = np.concatenate(dir_ia)
    dir_ib = np.concatenate(dir_ib)
    dir_ng = np.concatenate(dir_ng)
    dir_3d = np.concatenate(dir_3d)

    undir_pid = np.concatenate(undir_pid)
    undir_ia = np.concatenate(undir_ia)
    undir_ib = np.concatenate(undir_ib)
    undir_ng = np.concatenate(undir_ng)
    undir_3d = np.concatenate(undir_3d)

    print(f"Built pair indices ({len(dir_ia)} directed, {len(undir_ia)} undirected) at {time.time()-t0:.1f}s")

    seed_attn_vecs = []
    seed_intra_cos = []
    seed_common_norms = []
    seed_intra_norms = []
    seed_intra_mats = []

    for s_idx, s_dict in enumerate(b["seeds"]):
        cfg = C.CurriculumConfig(**s_dict["config_dict"])
        tower = C.UnifiedSiteTower(1781, 1781, 3008, cfg.hidden_dim, cfg.attention_heads, esm2_layer=cfg.esm2_layer).to(device)
        st_sub = {k[len("site_tower."):]: v for k, v in s_dict["model_state_dict"].items() if k.startswith("site_tower.")}
        tower.load_state_dict(st_sub, strict=True)
        tower.eval()

        ds_val = float(F.softplus(tower.attention.distance_strength).item())
        tau_val = float(tower.tau_div.item())
        c_norm_w = float(tower.common_head.weight.norm().item())
        i_norm_w = float(tower.intra_head.weight.norm().item())
        print(f"Seed {s_idx+1}: softplus(distance_strength)={ds_val:.4f} (raw={float(tower.attention.distance_strength.item()):.4f}), tau_div={tau_val:.4f}, ||W_common||={c_norm_w:.4f}, ||W_intra||={i_norm_w:.4f} ({i_norm_w/c_norm_w:.2f}x)")

        with torch.no_grad():
            lf, inf, _ = tower.esm2_adapter(t_n_loc, t_n_int, t_esm_z, pack.parent_ids, pack.parent_counts, pack.parent_multi)
            sh = tower.compute_shallow(lf, inf, t_pctx, pack.parent_ids)
            zero_c1 = sh.new_zeros((1, 256))
            h1, _ = tower.film1(sh.unsqueeze(0), zero_c1, enabled=True)
            h2 = tower.attention.forward_all_sites(h1, pack)
            h2, _ = tower.film2(h2, zero_c1, enabled=True)
            common_f, intra_f = tower.split_full_catalogue(tower.common_head(h2[0]), tower.intra_head(h2[0]), pack)
            intra_scaled = (tau_val * intra_f).cpu().numpy()
            common_np = common_f.cpu().numpy()
            seed_common_norms.append(np.linalg.norm(common_np, axis=1))
            seed_intra_norms.append(np.linalg.norm(intra_scaled, axis=1))
            seed_intra_mats.append(intra_scaled[scored_site_indices])

            qkv = tower.attention.qkv(tower.attention.pre_norm(h1[0])).view(-1, 3, 4, 32)
            q_all = qkv[:, 0].cpu().numpy()
            k_all = qkv[:, 1].cpu().numpy()

        # Vectorized cosine on all undirected pairs!
        in_u = intra_scaled / np.maximum(np.linalg.norm(intra_scaled, axis=1, keepdims=True), 1e-12)
        seed_intra_cos.append((in_u[undir_ia] * in_u[undir_ib]).sum(axis=1).astype(np.float32))

        # Vectorized per-group attention extraction
        h_chunks = []
        for (pid, grp), dmat in zip(elig_groups, group_dmat_list):
            ng = len(grp)
            logits = np.einsum("ihd,jhd->hij", q_all[grp], k_all[grp]) / math.sqrt(32.0)
            aff = np.where(np.isfinite(dmat), np.maximum(1.0 - dmat / 12.0, 0.0), 0.0)
            logits = logits + ds_val * aff[None, :, :]
            logits -= logits.max(axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=-1, keepdims=True)
            rr, cc = np.where(~np.eye(ng, dtype=bool))
            h_chunks.append(probs[:, rr, cc])
        seed_attn_vecs.append(np.concatenate(h_chunks, axis=1).astype(np.float32))

    print(f"Completed 3-seed forward & extraction at {time.time()-t0:.1f}s")

    # Align attention heads across seeds
    n_arr = dir_ng.astype(np.float32)
    exc0 = seed_attn_vecs[0] - (1.0 / n_arr)[None, :]
    aligned_attn = [seed_attn_vecs[0]]
    print("\n=== PILLAR 2: 4-HEAD INTRA-PROTEIN TRANSFORMER ATTENTION (3 SEEDS) ===")
    for s_idx in (1, 2):
        excs = seed_attn_vecs[s_idx] - (1.0 / n_arr)[None, :]
        rmat = np.array([[pearsonr(exc0[h0], excs[hs])[0] for hs in range(4)] for h0 in range(4)])
        row_ind, col_ind = linear_sum_assignment(-rmat)
        print(f"  Seed 1 vs Seed {s_idx+1} matched head excess-attention r:", [round(float(rmat[r, c]), 4) for r, c in zip(row_ind, col_ind)], "perm:", col_ind.tolist())
        aligned_attn.append(seed_attn_vecs[s_idx][col_ind])

    mean_attn = np.mean(aligned_attn, axis=0)
    fold_attn = mean_attn * n_arr[None, :]

    # Restrict sequence distance calculation to clean single-residue pairs so multi-site peptide keys never pollute distance!
    clean_dir = is_single_res[dir_ia] & is_single_res[dir_ib]
    seq_d = np.abs(res_pos[dir_ia] - res_pos[dir_ib])
    is_y_to_st = ((res_types[dir_ia] == "Y") & (res_types[dir_ib] != "Y")) | ((res_types[dir_ia] != "Y") & (res_types[dir_ib] == "Y"))
    is_yy = (res_types[dir_ia] == "Y") & (res_types[dir_ib] == "Y")
    is_st_to_y = (res_types[dir_ia] != "Y") & (res_types[dir_ib] == "Y")
    is_y_to_st_dir = (res_types[dir_ia] == "Y") & (res_types[dir_ib] != "Y")

    k_u = k_404 / np.maximum(np.linalg.norm(k_404, axis=1, keepdims=True), 1e-8)
    kmotif_cos = (k_u[dir_ia] * k_u[dir_ib]).sum(axis=1)

    # Compute correlation of each head's incoming key score with AlphaFold pLDDT/RSA (from af_27).
    cats = [
        ("Adjacent 1-2 aa", clean_dir & (seq_d >= 1) & (seq_d <= 2)),
        ("Priming 3-5 aa (SxxS/SxxxS)", clean_dir & (seq_d >= 3) & (seq_d <= 5)),
        ("Local cluster 6-15 aa", clean_dir & (seq_d >= 6) & (seq_d <= 15)),
        ("Medium 16-49 aa", clean_dir & (seq_d >= 16) & (seq_d <= 49)),
        ("Long-seq (>=50 aa) & 3D <6A!!", clean_dir & (seq_d >= 50) & np.isfinite(dir_3d) & (dir_3d < 6.0)),
        ("Long-seq (>=50 aa) & 3D 6-10A!", clean_dir & (seq_d >= 50) & np.isfinite(dir_3d) & (dir_3d >= 6.0) & (dir_3d < 10.0)),
        ("Long-seq (>=50 aa) & 3D 10-12A", clean_dir & (seq_d >= 50) & np.isfinite(dir_3d) & (dir_3d >= 10.0) & (dir_3d < 12.0)),
        ("Long-seq (>=50 aa) & 3D >=12A", clean_dir & (seq_d >= 50) & (~np.isfinite(dir_3d))),
        ("pTyr -> pTyr", clean_dir & is_yy),
        ("pSer/Thr -> pTyr (query ST, key Y)", clean_dir & is_st_to_y),
        ("pTyr -> pSer/Thr (query Y, key ST)", clean_dir & is_y_to_st_dir),
        ("Same-kinase motif (cos>0.6)", clean_dir & (kmotif_cos > 0.6)),
        ("Different-kinase motif (cos<0.0)", clean_dir & (kmotif_cos < 0.0)),
    ]
    print("\nPer-Head Attention Fold-Enrichment over Uniform (mean(A_ij * n_sites), 1.000 = uniform):")
    for cname, cmask in cats:
        vals = [round(float(fold_attn[h, cmask].mean()), 3) for h in range(4)]
        print(f"  {cname:36s} (n={int(cmask.sum()):7d}): H0={vals[0]:.3f}, H1={vals[1]:.3f}, H2={vals[2]:.3f}, H3={vals[3]:.3f} | Mean={np.mean(vals):.3f}")

    # Save top long-range (>=50 aa) + 3D (<10 A) allosteric pairs on scored single-residue sites!
    lr_mask = clean_dir & (seq_d >= 50) & np.isfinite(dir_3d) & (dir_3d < 10.0) & in_scored_set[dir_ia] & in_scored_set[dir_ib] & (dir_ng >= 5)
    max_fold = fold_attn.max(axis=0)
    lr_idx = np.flatnonzero(lr_mask)
    lr_ord = lr_idx[np.argsort(-max_fold[lr_idx])]

    print("\nTop 20 Long-Range Sequence (>=50 aa) + 3D Spatial (<10 A) Intra-Protein Attention Pairs:")
    seen_p = set()
    rows_lr = []
    for idx in lr_ord:
        ia, ib = int(dir_ia[idx]), int(dir_ib[idx])
        pk = (min(ia, ib), max(ia, ib))
        if pk in seen_p:
            continue
        seen_p.add(pk)
        bh = int(np.argmax(fold_attn[:, idx]))
        rows_lr.append({
            "gene": parent_genes[dir_pid[idx]],
            "site_query": site_gene_labels[ia],
            "site_key": site_gene_labels[ib],
            "n_sites": int(dir_ng[idx]),
            "seq_dist_aa": int(seq_d[idx]),
            "af3d_dist_A": float(dir_3d[idx]),
            "best_head": bh,
            "attn_prob_3seed": float(mean_attn[bh, idx]),
            "fold_over_uniform": float(fold_attn[bh, idx]),
            "mean4h_fold": float(fold_attn[:, idx].mean()),
            "motif_cos": float(kmotif_cos[idx]),
        })
        if len(rows_lr) <= 20:
            print(f"  {site_gene_labels[ia]:16s} -> {site_gene_labels[ib]:16s} (n={int(dir_ng[idx]):2d}, d_seq={int(seq_d[idx]):4d} aa, d_3D={dir_3d[idx]:4.1f} A): H{bh}={fold_attn[bh, idx]:.2f}x (p={mean_attn[bh, idx]:.3f}), 4H={fold_attn[:, idx].mean():.2f}x, motif_cos={kmotif_cos[idx]:+.2f}")
    pd.DataFrame(rows_lr[:500]).to_csv(OUT / "pillar2_longrange_3d_attention_pairs.tsv", sep="\t", index=False)

    # Pillar 3: Antagonistic switches
    ic0, ic1, ic2 = seed_intra_cos
    print("\n=== PILLAR 3: INTRA-PROTEIN ANTAGONISTIC PHOSPHORYLATION SWITCHES (3 SEEDS) ===")
    print(f"Cross-seed Pearson r of {len(ic0)} intra-protein cosines: r12={pearsonr(ic0, ic1)[0]:.4f}, r13={pearsonr(ic0, ic2)[0]:.4f}, r23={pearsonr(ic1, ic2)[0]:.4f}")
    ic_mean = (ic0 + ic1 + ic2) / 3.0
    c_norm_mean = np.mean(seed_common_norms, axis=0)
    i_norm_mean = np.mean(seed_intra_norms, axis=0)
    ms_mask = np.bincount(cat_pids, minlength=9989)[cat_pids] >= 2
    print(f"Multi-site catalogue ||L_common||={c_norm_mean[ms_mask].mean():.4f}, ||tau*L_intra||={i_norm_mean[ms_mask].mean():.4f} (ratio={i_norm_mean[ms_mask].mean()/c_norm_mean[ms_mask].mean():.3f}x)")

    clean_u = is_single_res[undir_ia] & is_single_res[undir_ib]
    u_seq = np.abs(res_pos[undir_ia] - res_pos[undir_ib])
    pair_str = np.minimum(i_norm_mean[undir_ia], i_norm_mean[undir_ib])
    antag_mask = clean_u & (undir_ng >= 5) & in_scored_set[undir_ia] & in_scored_set[undir_ib] & (pair_str > np.percentile(i_norm_mean[scored_site_indices], 70))
    antag_idx = np.flatnonzero(antag_mask)
    antag_ord = antag_idx[np.argsort(ic_mean[antag_idx] * pair_str[antag_idx])]

    print("\nTop 25 Strongest 3-Seed-Reproducible Intra-Protein Antagonistic Site Switches (n_sites>=5):")
    seen_ga = set()
    rows_antag = []
    for idx in antag_ord:
        ia, ib = int(undir_ia[idx]), int(undir_ib[idx])
        g = parent_genes[undir_pid[idx]]
        mc = float((k_u[ia] * k_u[ib]).sum())
        rows_antag.append({
            "gene": g, "site_a": site_gene_labels[ia], "site_b": site_gene_labels[ib],
            "n_sites": int(undir_ng[idx]), "seq_dist_aa": int(u_seq[idx]), "af3d_dist_A": float(undir_3d[idx]),
            "cos_s1": float(ic0[idx]), "cos_s2": float(ic1[idx]), "cos_s3": float(ic2[idx]), "cos_mean": float(ic_mean[idx]),
            "min_intra_norm": float(pair_str[idx]), "motif_cos": mc,
        })
        if g not in seen_ga and len(seen_ga) < 25:
            seen_ga.add(g)
            print(f"  {site_gene_labels[ia]:16s} vs {site_gene_labels[ib]:16s} (n={int(undir_ng[idx]):2d}, d_seq={int(u_seq[idx]):4d}): cos={ic_mean[idx]:+.3f} ({ic0[idx]:+.2f},{ic1[idx]:+.2f},{ic2[idx]:+.2f}), norm={pair_str[idx]:.3f}, motif_cos={mc:+.2f}")
    pd.DataFrame(rows_antag[:1000]).to_csv(OUT / "pillar3_intraprotein_antagonistic_switches.tsv", sep="\t", index=False)
