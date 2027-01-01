"""Loads condition-varying FiLM rewiring scores across 33,101 human phosphosites, annotates transcription factors and chromatin regulators from UniProt metadata, tests their enrichment among top rewired sites using Mann-Whitney and Fisher tests, and evaluates cross-lineage trans-driver rotation in held-out CPTAC cohorts. This determines whether lineage-dependent parameter modulation preferentially targets nuclear transcriptional and chromatin control nodes."""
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
import csv, importlib, importlib.util, json, math, os, re, sys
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
from scipy.stats import spearmanr, pearsonr, mannwhitneyu, fisher_exact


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


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
        raise SystemExit(0)
    WS = _scp2000_raw_cohorts_root()
    OUT = WS / "experiments/bulk/v2_weight_biology_discovery_20261201"
    sys.path.insert(0, str(WS))

    b_path = WS / "weights/scp2000_frozen_ensemble.pt"
    b = torch.load(b_path, map_location="cpu", weights_only=False)

    prep_base = _scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1")
    fit_in = dict(np.load(prep_base / "prepare-fitdev/fit_inputs.npz", allow_pickle=False))
    scored_keys = fit_in["ptm_keys"].astype(str)

    uniprot_path = WS / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene = {}
    acc_to_pname = {}
    with uniprot_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            pn = str(row.get("Protein names", "")).strip().lower()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()
                acc_to_pname[acc] = pn

    scored_accs = [k.split(":")[0] for k in scored_keys]
    scored_genes = np.array([acc_to_gene.get(a, a) for a in scored_accs], dtype=str)
    scored_labels = np.array([f"{g}:{k.split(':')[1]}" for g, k in zip(scored_genes, scored_keys)], dtype=str)

    # Also load DoRothEA / TF list + chromatin keywords from UniProt Protein names!
    dorothea_p = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/dorothea/dorothea_hs.tsv")
    tf_set = set()
    with dorothea_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tf_set.add(str(row.get("tf", "")).strip().upper())

    chrom_tf_kw = ("transcription", "chromatin", "histone", "homeobox", "zinc finger", "nuclear receptor", "coactivator", "corepressor", "methyltransferase", " bromodomain", "polycomb", "mediator")
    is_tf_chrom = np.array([
        (g in tf_set) or any(kw in acc_to_pname.get(a, "") for kw in chrom_tf_kw)
        for a, g in zip(scored_accs, scored_genes)
    ], dtype=bool)

    # Load condition-varying 3-layer FiLM rewiring across gamma(c)/beta(c) outputs (computed in step 05,
    # or computed directly via step 05's helper when run standalone -- NEVER using constant fit_delta_l_mean).
    film_cache_p = OUT / "pillar5_film_condition_varying_33101.npz"
    if film_cache_p.is_file():
        _fz = np.load(film_cache_p, allow_pickle=False)
        dl_norms = _fz["dl_norms"].astype(np.float32)
        ls_norms = _fz["ls_norms"].astype(np.float32)
    else:
        _spec05 = importlib.util.spec_from_file_location("_mod05_film", Path(__file__).with_name("05_lineage_film_rewiring_and_pSTY.py"))
        assert _spec05 is not None and _spec05.loader is not None
        _mod05 = importlib.util.module_from_spec(_spec05)
        _spec05.loader.exec_module(_mod05)
        _fres = _mod05.compute_condition_varying_film_rewiring(WS, b, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        dl_norms = _fres["dl_norms"].astype(np.float32)
        ls_norms = _fres["ls_norms"].astype(np.float32)

    rel_film_s = dl_norms / np.maximum(ls_norms, 0.15)
    print("Cross-seed Pearson r of condition-varying per-site rel_FiLM (RMS_c(Delta_L)/||L_static||):",
          round(pearsonr(rel_film_s[0], rel_film_s[1])[0], 4),
          round(pearsonr(rel_film_s[0], rel_film_s[2])[0], 4),
          round(pearsonr(rel_film_s[1], rel_film_s[2])[0], 4))
    rel_film = rel_film_s.mean(axis=0)

    # Enrichment of Transcription Factors & Chromatin Regulators in Top 1% / Top 5% FiLM-Rewired Sites!
    top1_mask = rel_film >= np.percentile(rel_film, 99.0)
    top5_mask = rel_film >= np.percentile(rel_film, 95.0)
    bot50_mask = rel_film <= np.percentile(rel_film, 50.0)

    a11 = int((top1_mask & is_tf_chrom).sum())
    a12 = int((top1_mask & ~is_tf_chrom).sum())
    a21 = int((~top1_mask & is_tf_chrom).sum())
    a22 = int((~top1_mask & ~is_tf_chrom).sum())
    or_1, p_1 = fisher_exact([[a11, a12], [a21, a22]], alternative="greater")
    mwu_p_tf = mannwhitneyu(rel_film[is_tf_chrom], rel_film[~is_tf_chrom], alternative="greater")[1]

    print(f"\n=== LINEAGE-FiLM CHROMATIN / TRANSCRIPTIONAL REGULATOR ENRICHMENT (33,101 SITES) ===")
    print(f"  Baseline TF/Chromatin fraction across all 33,101 sites = {is_tf_chrom.mean()*100:.1f}% ({is_tf_chrom.sum()}/33101)")
    print(f"  Top 1% FiLM-Rewired Sites (n={top1_mask.sum()}): TF/Chromatin = {is_tf_chrom[top1_mask].mean()*100:.1f}% ({a11}/{top1_mask.sum()}, Odds Ratio = {or_1:.2f}, Fisher P = {p_1:.2e})")
    print(f"  Top 25 FiLM-Rewired Sites: TF/Chromatin = {is_tf_chrom[np.argsort(-rel_film)[:25]].sum()}/25 ({is_tf_chrom[np.argsort(-rel_film)[:25]].mean()*100:.1f}%)")
    print(f"  Global Mann-Whitney P (TF/Chromatin rel_FiLM > Non-TF/Chromatin) = {mwu_p_tf:.2e}")

    # Held-out VAL 793 Cross-Lineage Rotation Test (cohorts with >=18 patients!)
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_y = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y), val_y, np.nan)

    st_counts = {s: int((val_st == s).sum()) for s in np.unique(val_st)}
    elig_studies = [s for s, c in sorted(st_counts.items(), key=lambda x: -x[1]) if c >= 18]
    print(f"\nVAL 793 cohorts with >=18 tumors: {len(elig_studies)} studies (total={sum(st_counts[s] for s in elig_studies)} tumors): {[(s, st_counts[s]) for s in elig_studies[:10]]}")

    rna_ws = val_rna.copy()
    for s in np.unique(val_st):
        sel = val_st == s
        rna_ws[sel] -= rna_ws[sel].mean(axis=0, keepdims=True)
    u_v, _, _ = np.linalg.svd(rna_ws, full_matrices=False)
    z12 = u_v[:, :12]

    rot_scores = np.full(len(scored_keys), np.nan, dtype=np.float32)
    within_r2 = np.full(len(scored_keys), np.nan, dtype=np.float32)

    for j in range(len(scored_keys)):
        vecs, r2s = [], []
        for s in elig_studies:
            sel = (val_st == s) & np.isfinite(val_y[:, j])
            if sel.sum() >= 15:
                yv = val_y[sel, j] - val_y[sel, j].mean()
                yn = np.linalg.norm(yv)
                if yn > 1e-6:
                    zv = z12[sel] - z12[sel].mean(axis=0, keepdims=True)
                    zn = np.maximum(np.linalg.norm(zv, axis=0), 1e-6)
                    cv = (zv.T @ yv) / (zn * yn)
                    cn = np.linalg.norm(cv)
                    if cn > 0.35:
                        vecs.append(cv / cn)
                        r2s.append(cn * cn)
        if len(vecs) >= 4:
            vmat = np.stack(vecs)
            cmat = vmat @ vmat.T
            iu = np.triu_indices(len(vecs), k=1)
            rot_scores[j] = float(1.0 - cmat[iu].mean())
            within_r2[j] = float(np.mean(r2s))

    ok_idx = np.flatnonzero(np.isfinite(rot_scores))
    x_snr = within_r2[ok_idx]
    y_rot = rot_scores[ok_idx]
    b_snr = np.polyfit(x_snr, y_rot, 1)
    rot_adj = y_rot - np.polyval(b_snr, x_snr)
    f_sub = rel_film[ok_idx]

    rho_rot, p_rot = spearmanr(f_sub, rot_adj)
    q_hi = f_sub >= np.percentile(f_sub, 80)
    q_lo = f_sub <= np.percentile(f_sub, 20)
    p_mwu = mannwhitneyu(y_rot[q_hi], y_rot[q_lo], alternative="greater")[1]
    p_mwu_adj = mannwhitneyu(rot_adj[q_hi], rot_adj[q_lo], alternative="greater")[1]
    fdr_05b = _bh_fdr(np.array([p_1, mwu_p_tf, p_rot, p_mwu, p_mwu_adj], dtype=np.float64))
    print(f"Evaluated {len(ok_idx)} signal-bearing sites across {len(elig_studies)} held-out VAL 793 cohorts:")
    print(f"  Condition-varying rel_FiLM vs SNR-adjusted Cross-Lineage Regulatory Rotation: Spearman rho = {rho_rot:+.4f} (P = {p_rot:.2e}, BH-FDR = {fdr_05b[2]:.2e})")
    print(f"  Top 20% FiLM-Rewired rotation = {y_rot[q_hi].mean():.4f} vs Bottom 20% Static = {y_rot[q_lo].mean():.4f} (raw MWU P = {p_mwu:.2e}, SNR-adj MWU P = {p_mwu_adj:.2e}, BH-FDR = {fdr_05b[4]:.2e})")

    pd.DataFrame({
        "site_key": scored_keys,
        "site_label": scored_labels,
        "gene": scored_genes,
        "is_tf_or_chromatin": is_tf_chrom,
        "film_metric": "condition_varying_3layer_gamma_beta_rms",
        "rel_film_s1": rel_film_s[0], "rel_film_s2": rel_film_s[1], "rel_film_s3": rel_film_s[2],
        "rel_film_mean": rel_film,
        "val793_cross_lineage_rotation": rot_scores,
    }).to_csv(OUT / "pillar5_lineage_film_rewiring_33101.tsv", sep="\t", index=False)
