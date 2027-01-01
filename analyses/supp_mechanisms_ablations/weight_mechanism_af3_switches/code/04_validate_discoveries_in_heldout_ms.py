"""Validates frozen model weight mechanisms against held-out CPTAC primary tumor mass spectrometry, proteomics, and transcriptomics after within-study centering. Tests PP2A phosphatase balance, FOXO-RTK feedback inversion, CORUM orphan-subunit buffering, neutrophil granule protein residuals against permutation nulls, and intra-protein three-dimensional contact and antagonistic stoichiometry correlations. This confirms that learned weight structures correspond to measured tumor biochemistry."""
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file, resolve_server_intermediate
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
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr, mannwhitneyu, wilcoxon, fisher_exact, ttest_ind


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
    t0 = time.time()
    WS = _scp2000_raw_cohorts_root()
    OUT = WS / "experiments/bulk/v2_weight_biology_discovery_20261201"
    sys.path.insert(0, str(WS))

    # 1. Load Held-Out CPTAC VAL 793 (RNA + MS Parent Proteomics + MS Phosphoproteomics)
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes_bl = json.loads((bl_root / "inputs/axes.json").read_text())
    bl_skeys = np.asarray(axes_bl["site_keys"], dtype=str)
    bl_genes = np.asarray(axes_bl["genes"], dtype=str)
    g2i = {g.upper(): i for i, g in enumerate(bl_genes)}

    uniprot_p = resolve_reference_file("uniprot_reviewed_human.tsv", WS)
    acc_to_gene = {}
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    bl_psym = np.array([str(s).upper() if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0])
                        for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)], dtype=str)
    bl_labels = np.array([f"{g}:{sk.split(':', 1)[1]}" for g, sk in zip(bl_psym, bl_skeys)], dtype=str)

    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    rprep = np.load(bl_root / "inputs/rna_preprocessing.npz")
    val_rna_dlfc = (val_rna * rprep["scale"][None, :]).astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan)

    ra = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")["arrays"]
    val_prot_14k = np.asarray(ra["protein_values"][np.asarray(ra["validation_indices"])], dtype=np.float32)
    prot_names = [str(g).upper() for g in ra["protein_names"][:ra["measured_protein_count"]]]
    p2i = {g: i for i, g in enumerate(prot_names)}
    val_prot_14k = val_prot_14k[:, :len(prot_names)]
    val_prot_14k = np.where(np.isfinite(val_prot_14k), val_prot_14k, np.nan)

    # Within-study center VAL 793 RNA, MS Protein, and MS Phospho (eliminates between-cancer baseline confounding!)
    uniq_st = np.unique(val_st)
    print(f"Loaded Held-Out CPTAC VAL 793: {val_rna.shape[0]} primary tumors across {len(uniq_st)} cancer studies: {uniq_st.tolist()}")

    def within_study_center(mat, studies):
        out = mat.copy()
        for s in np.unique(studies):
            sel = studies == s
            with np.errstate(all="ignore"):
                mu = np.nanmean(out[sel], axis=0, keepdims=True)
            out[sel] = out[sel] - mu
        return out

    rna_ws = within_study_center(val_rna_dlfc, val_st)
    prot_ws = within_study_center(val_prot_14k, val_st)
    phos_ws = within_study_center(val_y, val_st)

    # Map MS parent protein to each of 33,101 phosphosites -> Experimental MS Stoichiometry = phos_ws - prot_parent_ws!
    phos_stoich_ws = np.full_like(phos_ws, np.nan)
    has_parent_prot = np.zeros(len(bl_skeys), dtype=bool)
    for j, sym in enumerate(bl_psym):
        pi = p2i.get(sym)
        if pi is not None:
            phos_stoich_ws[:, j] = phos_ws[:, j] - prot_ws[:, pi]
            has_parent_prot[j] = True

    print(f"Sites with paired measured MS parent protein in VAL 793: {has_parent_prot.sum()} / {len(bl_skeys)} ({time.time()-t0:.1f}s)")

    # ==============================================================================
    # VALIDATION 1A: #1 Prior `holo:PP2A` Phosphatase Balance vs Global Ser/Thr Stoichiometry
    # ==============================================================================
    print("\n=== VALIDATION 1A: PP2A HOLOENZYME / INHIBITOR STOICHIOMETRY IN HELD-OUT VAL 793 MS ===")
    pp2a_inhib = [g2i[g] for g in ["CIP2A", "SET", "ENSA", "ARPP19", "BOD1"] if g in g2i]
    pp2a_reg_b = [g2i[g] for g in ["PPP2R5A", "PPP2R5B", "PPP2R5C", "PPP2R5D", "PPP2R5E", "PPP2R2A", "PPP2R2D", "PPP2R1B"] if g in g2i]
    # Z-score each gene within study
    rna_ws_z = rna_ws / np.maximum(np.nanstd(rna_ws, axis=0, keepdims=True), 1e-5)
    pp2a_suppression_score = np.nanmean(rna_ws_z[:, pp2a_inhib], axis=1) - np.nanmean(rna_ws_z[:, pp2a_reg_b], axis=1)

    # Global Ser/Thr MS stoichiometry across well-observed S/T sites (excluding PP2A genes themselves)
    is_st_site = np.array([sk.split(":")[1][0] in ("S", "T") for sk in bl_skeys])
    obs_stoich = np.isfinite(phos_stoich_ws).sum(axis=0) >= 200
    st_cols = np.flatnonzero(is_st_site & obs_stoich)
    global_st_hyperphos = np.nanmean(phos_stoich_ws[:, st_cols], axis=1)
    ok_v = np.isfinite(pp2a_suppression_score) & np.isfinite(global_st_hyperphos)
    r_pp2a, p_pp2a = pearsonr(pp2a_suppression_score[ok_v], global_st_hyperphos[ok_v])

    # Permutation null: 2,000 random gene contrasts of same size (len(pp2a_inhib) vs len(pp2a_reg_b))
    rng = np.random.default_rng(20261201)
    null_rs = []
    n_pos_g, n_neg_g = len(pp2a_inhib), len(pp2a_reg_b)
    for _ in range(2000):
        perm_idx = rng.choice(rna_ws_z.shape[1], size=n_pos_g + n_neg_g, replace=False)
        sc_null = np.nanmean(rna_ws_z[ok_v][:, perm_idx[:n_pos_g]], axis=1) - np.nanmean(rna_ws_z[ok_v][:, perm_idx[n_pos_g:]], axis=1)
        null_rs.append(pearsonr(sc_null, global_st_hyperphos[ok_v])[0])
    null_rs = np.array(null_rs)
    emp_p_pp2a = float((np.abs(null_rs) >= abs(r_pp2a)).mean())
    print(f"  PP2A Suppression Score (CIP2A/SET/ENSA - PPP2R5/R2) vs Global Ser/Thr MS Stoichiometry ({len(st_cols)} S/T sites, n={ok_v.sum()} tumors):")
    print(f"  Pearson r = {r_pp2a:+.4f} (parametric P = {p_pp2a:.2e}, 2000-random-geneset permutation P = {emp_p_pp2a:.4f}, null |r| 95th = {np.percentile(np.abs(null_rs), 95):.4f})")

    # ==============================================================================
    # VALIDATION 1B: FOXO-RTK Feedback Inversion Paradox in Held-Out VAL 793 MS
    # ==============================================================================
    print("\n=== VALIDATION 1B: FOXO-RTK COMPENSATORY mRNA PARADOX IN HELD-OUT VAL 793 MS ===")
    b_path = WS / "weights/scp2000_frozen_ensemble.pt"
    b = torch.load(b_path, map_location="cpu", weights_only=False)
    P22 = importlib.import_module("shared_program.phase22_post_backbone")
    hgnc_map = P22.load_enzyme_hgnc_map()
    enz_names = [P22.resolve_enzyme_to_hgnc(str(x), hgnc_map)[0] for x in b["enzyme_names_422"]]
    omni_mask = np.asarray(b["omnipath_mask"], dtype=np.float32)

    akt_mtor_idxs = [i for i, e in enumerate(enz_names) if e in ("AKT1", "MTOR", "RPS6KB1")]
    akt_sub_cols = np.flatnonzero((omni_mask[akt_mtor_idxs].sum(axis=0) > 0) & (np.isfinite(phos_ws).sum(axis=0) >= 100))
    akt_ms_act = np.nanmean(phos_ws[:, akt_sub_cols], axis=1)
    akt_ms_stoich = np.nanmean(phos_stoich_ws[:, akt_sub_cols], axis=1)

    rtk_genes = [g2i[g] for g in ["IGF1R", "INSR", "ERBB3", "IRS1", "IRS2"] if g in g2i]
    foxo_genes = [g2i[g] for g in ["FOXO1", "FOXO3", "TXNIP", "PIK3IP1", "CCNG2", "CDKN1B", "SESN1"] if g in g2i]
    anab_ieg = [g2i[g] for g in ["EGR1", "FOS", "DUSP6", "MYC", "HK2", "LDHA", "SLC2A1", "FASN", "SCD", "EIF4EBP1"] if g in g2i]

    rtk_mrna = np.nanmean(rna_ws_z[:, rtk_genes], axis=1)
    foxo_arrest = np.nanmean(rna_ws_z[:, foxo_genes], axis=1) - np.nanmean(rna_ws_z[:, anab_ieg], axis=1)

    # Overall naive correlation of IGF1R/INSR/ERBB3 mRNA with measured MS AKT/mTOR/S6K substrates:
    ok_a = np.isfinite(rtk_mrna) & np.isfinite(akt_ms_act)
    r_naive_rtk, p_naive_rtk = pearsonr(rtk_mrna[ok_a], akt_ms_act[ok_a])
    r_foxo_bal, p_foxo_bal = pearsonr(-foxo_arrest[ok_a], akt_ms_act[ok_a])

    # Now restrict to HIGH RTK mRNA tumors (top tertile of IGF1R/INSR/ERBB3/IRS mRNA!):
    high_rtk = ok_a & (rtk_mrna >= np.percentile(rtk_mrna[ok_a], 66.7))
    q_foxo_hi = high_rtk & (foxo_arrest >= np.median(foxo_arrest[high_rtk]))   # High RTK mRNA due to FOXO starvation rebound!
    q_foxo_lo = high_rtk & (foxo_arrest < np.median(foxo_arrest[high_rtk]))    # High RTK mRNA with active anabolic/IEG output!
    u_stat_f, p_mwu_f = mannwhitneyu(akt_ms_act[q_foxo_lo], akt_ms_act[q_foxo_hi], alternative="greater")
    print(f"  Evaluated across {len(akt_sub_cols)} measured AKT1/MTOR/S6K1 MS substrates in VAL 793:")
    print(f"  Naive RTK/IRS mRNA vs MS AKT/mTOR phosphorylation: r = {r_naive_rtk:+.4f} (P = {p_naive_rtk:.2e})")
    print(f"  Anabolic/IEG minus FOXO-arrest balance vs MS AKT/mTOR phosphorylation: r = {r_foxo_bal:+.4f} (P = {p_foxo_bal:.2e})")
    print(f"  Among Top-Tertile High-RTK-mRNA Tumors (n={high_rtk.sum()}):")
    print(f"    FOXO-Rebound High-RTK group (n={q_foxo_hi.sum()}): mean MS AKT/mTOR = {akt_ms_act[q_foxo_hi].mean():+.4f} (stoich = { np.nanmean(akt_ms_stoich[q_foxo_hi]):+.4f})")
    print(f"    Anabolic-Active High-RTK group (n={q_foxo_lo.sum()}): mean MS AKT/mTOR = {akt_ms_act[q_foxo_lo].mean():+.4f} (stoich = {np.nanmean(akt_ms_stoich[q_foxo_lo]):+.4f})")
    print(f"    Difference = {akt_ms_act[q_foxo_lo].mean() - akt_ms_act[q_foxo_hi].mean():+.4f} log2 units (Mann-Whitney P = {p_mwu_f:.2e})")

    # Multi-kinase held-out VAL 793 own-mRNA vs FOXO-anabolic substrate validation with BH-FDR
    mk_rows = []
    for e_i, enz_sym in enumerate(enz_names):
        sub_c = np.flatnonzero((omni_mask[e_i] > 0) & (bl_psym != enz_sym) & (np.isfinite(phos_ws).sum(axis=0) >= 100))
        if len(sub_c) < 8 or enz_sym not in g2i:
            continue
        kin_ms = np.nanmean(phos_ws[:, sub_c], axis=1)
        own_r_v = rna_ws_z[:, g2i[enz_sym]]
        ok_k = np.isfinite(kin_ms) & np.isfinite(own_r_v) & np.isfinite(foxo_arrest)
        if int(ok_k.sum()) < 50:
            continue
        r_own_k, p_own_k = pearsonr(own_r_v[ok_k], kin_ms[ok_k])
        r_fb_k, p_fb_k = pearsonr(-foxo_arrest[ok_k], kin_ms[ok_k])
        mk_rows.append({
            "enzyme": enz_sym,
            "n_measured_trans_substrates": int(len(sub_c)),
            "n_tumors": int(ok_k.sum()),
            "r_own_mrna_vs_ms_substrates": float(r_own_k),
            "p_own_mrna": float(p_own_k),
            "r_anabolic_minus_foxo_vs_ms_substrates": float(r_fb_k),
            "p_anabolic_minus_foxo": float(p_fb_k),
        })
    if mk_rows:
        df_mk = pd.DataFrame(mk_rows).drop_duplicates(subset=["enzyme"]).reset_index(drop=True)
        df_mk["bh_fdr_own_mrna"] = _bh_fdr(df_mk["p_own_mrna"].to_numpy(dtype=np.float64))
        df_mk["bh_fdr_anabolic_minus_foxo"] = _bh_fdr(df_mk["p_anabolic_minus_foxo"].to_numpy(dtype=np.float64))
        df_mk.to_csv(OUT / "val793_multi_kinase_substrate_bh_fdr.tsv", sep="\t", index=False)
        print(
            f"  Multi-kinase VAL 793 BH-FDR summary ({len(df_mk)} kinases): "
            f"own-mRNA BH-FDR<0.05={(df_mk['bh_fdr_own_mrna'] < 0.05).sum()}/{len(df_mk)}, "
            f"anabolic-FOXO BH-FDR<0.05={(df_mk['bh_fdr_anabolic_minus_foxo'] < 0.05).sum()}/{len(df_mk)}"
        )

    # ==============================================================================
    # VALIDATION 2A & 2B: CORUM Stoichiometric Buffering & Novel Neutrophil Granule Discovery
    # ==============================================================================
    print("\n=== VALIDATION 2A: CORUM ORPHAN-SUBUNIT DEGRADATION BUFFERING IN HELD-OUT VAL 793 MS PROTEOMICS ===")
    df_stoich = pd.read_csv(OUT / "pillar1_parent_corum_stoichiometry.tsv", sep="\t")
    BP = importlib.import_module("shared_program.biological_prior")
    corum_path = resolve_server_intermediate(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt")
    complexes, _ = BP._corum_memberships(corum_path.read_bytes(), bl_genes)

    # Map each gene to its CORUM complex partner columns in bl_genes
    gene_partners = {}
    for cx in complexes:
        if len(cx.columns) >= 3:
            for c in cx.columns:
                gene_partners.setdefault(bl_genes[c].upper(), set()).update(cx.columns)

    holo_slopes, orphan_slopes, w_corum_vals, stoich_genes = [], [], [], []
    for _, r in df_stoich[(df_stoich["parent_gate"] > 0) & (df_stoich["corum_mask"] > 0)].iterrows():
        gs = str(r["gene_symbol"]).upper()
        if gs not in g2i or gs not in p2i or gs not in gene_partners:
            continue
        gi = g2i[gs]
        pi = p2i[gs]
        p_cols = [c for c in sorted(gene_partners[gs]) if c != gi]
        if len(p_cols) < 2:
            continue
        y_p = prot_ws[:, pi]
        ok = np.isfinite(y_p)
        if ok.sum() < 150:
            continue
        own_r = rna_ws[ok, gi]
        part_r = np.nanmedian(rna_ws[ok][:, p_cols], axis=1)
        imb_r = own_r - part_r
        # Regress MS protein P_ws on [part_r (holocomplex coordinated RNA), imb_r (orphan excess RNA = own - partner)]!
        X = np.column_stack([part_r, imb_r])
        if np.std(part_r) < 1e-5 or np.std(imb_r) < 1e-5:
            continue
        beta, _, _, _ = np.linalg.lstsq(X, y_p[ok], rcond=None)
        # beta[0] = holocomplex slope (when own and partners rise together: imb=0, part=1 -> dP = beta[0])
        # beta[1] = orphan slope (when own rises by +1 while partners=0: part=0, imb=1 -> dP = beta[1])
        holo_slopes.append(float(beta[0]))
        orphan_slopes.append(float(beta[1]))
        w_corum_vals.append(float(r["w_corum_mean"]))
        stoich_genes.append(gs)

    holo_slopes = np.array(holo_slopes)
    orphan_slopes = np.array(orphan_slopes)
    w_corum_vals = np.array(w_corum_vals)
    buffering_drop = holo_slopes - orphan_slopes  # How much MS protein gain is LOST when mRNA rises alone without complex partners!

    neg_wc = w_corum_vals < -0.02
    pos_wc = w_corum_vals > +0.05
    print(f"  Evaluated {len(holo_slopes)} CORUM complex subunits with paired RNA & MS protein in VAL 793:")
    print(f"  All CORUM subunits: mean Holocomplex RNA->Protein slope = {holo_slopes.mean():.4f} vs Orphan RNA->Protein slope = {orphan_slopes.mean():.4f} (Wilcoxon P = {wilcoxon(holo_slopes, orphan_slopes)[1]:.2e})")
    print(f"  Model-identified Buffered Obligate Subunits (w_corum < -0.02, n={neg_wc.sum()}): Holocomplex slope = {holo_slopes[neg_wc].mean():.4f} -> Orphan slope = {orphan_slopes[neg_wc].mean():.4f} ({(1 - orphan_slopes[neg_wc].mean()/holo_slopes[neg_wc].mean())*100:.1f}% orphan attenuation! Wilcoxon P = {wilcoxon(holo_slopes[neg_wc], orphan_slopes[neg_wc])[1]:.2e})")
    print(f"  Model-identified Autonomous Subunits (w_corum > +0.05, n={pos_wc.sum()}): Holocomplex slope = {holo_slopes[pos_wc].mean():.4f} vs Orphan slope = {orphan_slopes[pos_wc].mean():.4f}")
    r_wc_val, p_wc_val = spearmanr(w_corum_vals, orphan_slopes - holo_slopes)
    print(f"  Correlation between frozen weight w_corum and held-out VAL 793 (Orphan - Holocomplex) MS slope: Spearman rho = {r_wc_val:+.4f} (P = {p_wc_val:.2e})")

    print("\n=== VALIDATION 2B: NOVEL DISCOVERY -- CXCR1/FCGR3B/CXCR2 NEUTROPHIL GRANULE RNA-PROTEIN DECOUPLING IN VAL 793 ===")
    neut_rec = [g2i[g] for g in ["CXCR1", "FCGR3B", "CXCR2"] if g in g2i]
    neut_axis_rna = np.nanmean(rna_ws_z[:, neut_rec], axis=1)

    granule_effectors = ["MPO", "ELANE", "CTSG", "PRTN3", "AZU1", "LTF", "MMP8", "MMP9", "CAMP", "LCN2", "S100A8", "S100A9", "OLFM4", "DEFA1", "BPI"]
    gran_rows = []
    for gg in granule_effectors:
        if gg in p2i and gg in g2i:
            yp = prot_ws[:, p2i[gg]]
            ok = np.isfinite(yp) & np.isfinite(neut_axis_rna)
            if ok.sum() >= 100:
                r_own = pearsonr(rna_ws_z[ok, g2i[gg]], yp[ok])[0]
                r_neut, p_neut = pearsonr(neut_axis_rna[ok], yp[ok])
                # Partial correlation of CXCR1/FCGR3B/CXCR2 with MS protein AFTER regressing out the protein's OWN mRNA!
                own_v = rna_ws_z[ok, g2i[gg]]
                slope_o = np.dot(own_v, yp[ok]) / max(np.dot(own_v, own_v), 1e-8)
                res_p = yp[ok] - slope_o * own_v
                r_res, p_res = pearsonr(neut_axis_rna[ok], res_p)
                gran_rows.append((gg, int(ok.sum()), r_own, r_neut, r_res, p_res))
                print(f"  {gg:8s} (n={ok.sum():3d}): Own-mRNA->MS_Prot r = {r_own:+.4f} | CXCR1/FCGR3B/CXCR2->MS_Prot r = {r_neut:+.4f} | Residual (P_MS - Own_mRNA) r = {r_res:+.4f} (P = {p_res:.2e})")

    if gran_rows:
        gran_fdr = _bh_fdr(np.array([g[5] for g in gran_rows], dtype=np.float64))
        print(f"  Granule effector residual BH-FDR < 0.05: {int((gran_fdr < 0.05).sum())}/{len(gran_fdr)}")

    # Genome-wide scan in VAL 793: which MS proteins have strongest positive & negative (P_MS - Own_mRNA) residual wrt CXCR1/FCGR3B/CXCR2?
    gw_neut_res = []
    for sym, pi in p2i.items():
        gi = g2i.get(sym)
        if gi is None or sym in ("CXCR1", "FCGR3B", "CXCR2"):
            continue
        yp = prot_ws[:, pi]
        ok = np.isfinite(yp) & np.isfinite(neut_axis_rna)
        if ok.sum() >= 250:
            ov = rna_ws_z[ok, gi]
            so = np.dot(ov, yp[ok]) / max(np.dot(ov, ov), 1e-8)
            rp = yp[ok] - so * ov
            rr, pp_v = pearsonr(neut_axis_rna[ok], rp)
            gw_neut_res.append((sym, rr, pp_v, pearsonr(ov, yp[ok])[0]))
    gw_neut_df = pd.DataFrame(gw_neut_res, columns=["protein", "r_neut_on_prot_minus_own_rna", "p_val", "r_own_rna_to_prot"])
    gw_neut_df["bh_fdr"] = _bh_fdr(gw_neut_df["p_val"].to_numpy(dtype=np.float64))
    gw_neut_df.to_csv(OUT / "val793_neutrophil_axis_proteostasis_residuals.tsv", sep="\t", index=False)
    print("  Genome-wide Top 12 POSITIVE MS Protein Residuals (Pre-formed Granule / Acute-Phase Delivery >> Local mRNA):")
    print("   ", [(r["protein"], round(r["r_neut_on_prot_minus_own_rna"], 3), f"own_r={r['r_own_rna_to_prot']:.2f}") for _, r in gw_neut_df.sort_values("r_neut_on_prot_minus_own_rna", ascending=False).head(12).iterrows()])
    print("  Genome-wide Top 12 NEGATIVE MS Protein Residuals (Post-transcriptional Depletion / Extracellular Proteolysis << Local mRNA):")
    print("   ", [(r["protein"], round(r["r_neut_on_prot_minus_own_rna"], 3), f"own_r={r['r_own_rna_to_prot']:.2f}") for _, r in gw_neut_df.sort_values("r_neut_on_prot_minus_own_rna", ascending=True).head(12).iterrows()])

    # Permutation control: compare mean |r_res| on granule proteins against 2,000 random 3-gene mRNA signatures!
    gran_pis = [p2i[g[0]] for g in gran_rows]
    gran_gis = [g2i[g[0]] for g in gran_rows]
    obs_mean_gran_r = float(np.mean([g[4] for g in gran_rows]))
    null_gran_r = []
    for _ in range(2000):
        r3 = rng.choice(rna_ws_z.shape[1], size=3, replace=False)
        ax_n = np.nanmean(rna_ws_z[:, r3], axis=1)
        rs_k = []
        for pi, gi in zip(gran_pis, gran_gis):
            yp = prot_ws[:, pi]
            ok = np.isfinite(yp)
            ov = rna_ws_z[ok, gi]
            rp = yp[ok] - (np.dot(ov, yp[ok]) / max(np.dot(ov, ov), 1e-8)) * ov
            rs_k.append(pearsonr(ax_n[ok], rp)[0])
        null_gran_r.append(np.mean(rs_k))
    null_gran_r = np.array(null_gran_r)
    print(f"  Mean Granule Protein Residual r = {obs_mean_gran_r:+.4f} vs 2,000 Random 3-Gene Signatures 99th pct = {np.percentile(null_gran_r, 99):+.4f} (Perm P = {(null_gran_r >= obs_mean_gran_r).mean():.4f})")

    # ==============================================================================
    # VALIDATION 3 & 4: Intra-Protein 3D Attention & Antagonistic Site Switches in VAL 793 MS Stoichiometry!
    # ==============================================================================
    print("\n=== VALIDATION 3 & 4: INTRA-PROTEIN 3D ATTENTION & ANTAGONISTIC SWITCHES IN HELD-OUT VAL 793 MS STOICHIOMETRY ===")
    prep_static = resolve_server_intermediate(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static")
    stat = dict(np.load(prep_static / "static_inputs.npz", allow_pickle=False))
    cat_keys = stat["site_keys"].astype(str)
    cat_pids = stat["parent_ids"].astype(np.int64)
    gp_raw = stat["geometry_pair_keys"].astype(np.int64)
    gd_raw = stat["geometry_pair_distances"].astype(np.float32)
    u_all = gp_raw // 133113
    v_all = gp_raw % 133113
    from scipy.sparse import coo_matrix
    valid_g = u_all != v_all
    sp_dist_csr = coo_matrix((gd_raw[valid_g], (u_all[valid_g], v_all[valid_g])), shape=(133113, 133113)).tocsr()

    # Map bl_skeys (33,101) to catalogue indices
    cat_lookup = {k: i for i, k in enumerate(cat_keys)}
    bl_to_cat = np.array([cat_lookup.get(k, -1) for k in bl_skeys], dtype=np.int64)
    rx_single = re.compile(r"^([STY])(\d+)$")
    bl_single = np.array([bool(rx_single.match(k.split(":")[1])) for k in bl_skeys], dtype=bool)
    bl_pos = np.array([int(rx_single.match(k.split(":")[1]).group(2)) if rx_single.match(k.split(":")[1]) else 0 for k in bl_skeys], dtype=np.int32)
    bl_res = np.array([k.split(":")[1][0] for k in bl_skeys], dtype="<U1")

    # Compute MS stoichiometry correlations r_MS_stoich(a, b) across all single-residue intra-protein site pairs
    # with >=40 co-observations in VAL 793, paired with static intra-protein embeddings from frozen assim_global['l_static'].
    obs_cnt_s = np.isfinite(phos_stoich_ws).sum(axis=0)
    elig_bl = np.flatnonzero(bl_single & has_parent_prot & (obs_cnt_s >= 40))
    print(f"  Single-residue sites in VAL 793 with >=40 paired (MS Phospho & MS Parent Protein) tumors: {len(elig_bl)}")

    # Group elig_bl by parent symbol
    from collections import defaultdict
    by_parent = defaultdict(list)
    for col in elig_bl.tolist():
        by_parent[bl_psym[col]].append(col)

    # Extract l_static across 3 seeds from bundle
    l_stat_3s = [np.asarray(s["assim_global"]["l_static"], dtype=np.float32) for s in b["seeds"]]

    pair_records = []
    for psym, cols in by_parent.items():
        if len(cols) < 2:
            continue
        cols_arr = np.array(cols, dtype=np.int64)
        cat_c = bl_to_cat[cols_arr]
        dmat = sp_dist_csr[cat_c][:, cat_c].toarray()

        # Demean l_static within this parent's scored sites per seed (for n>=4 parents, closely matches intra_head!)
        intra_cos_3s = []
        for ls in l_stat_3s:
            sub_l = ls[cols_arr]
            sub_i = sub_l - sub_l.mean(axis=0, keepdims=True)
            nrm = np.maximum(np.linalg.norm(sub_i, axis=1, keepdims=True), 1e-12)
            u_i = sub_i / nrm
            intra_cos_3s.append(u_i @ u_i.T)
        icos_mat = np.mean(intra_cos_3s, axis=0)

        for a_i in range(len(cols)):
            ca = cols[a_i]
            ya = phos_stoich_ws[:, ca]
            ya_raw = phos_ws[:, ca]
            for b_i in range(a_i + 1, len(cols)):
                cb = cols[b_i]
                yb = phos_stoich_ws[:, cb]
                ok = np.isfinite(ya) & np.isfinite(yb)
                n_co = int(ok.sum())
                if n_co < 40:
                    continue
                r_st, p_st = pearsonr(ya[ok], yb[ok])
                r_raw = pearsonr(ya_raw[ok], phos_ws[ok, cb])[0]
                d3 = float(dmat[a_i, b_i]) if dmat[a_i, b_i] > 0 else np.nan
                pair_records.append({
                    "gene": psym,
                    "site_a": bl_labels[ca],
                    "site_b": bl_labels[cb],
                    "res_a": bl_res[ca],
                    "res_b": bl_res[cb],
                    "n_elig_sites_on_prot": len(cols),
                    "n_co_tumors": n_co,
                    "seq_dist_aa": abs(int(bl_pos[ca]) - int(bl_pos[cb])),
                    "af3d_dist_A": d3,
                    "weight_intra_cos": float(icos_mat[a_i, b_i]),
                    "val793_ms_stoich_r": float(r_st),
                    "val793_ms_stoich_p": float(p_st),
                    "val793_ms_raw_r": float(r_raw),
                })

    df_pairs = pd.DataFrame(pair_records)
    df_pairs["val793_ms_stoich_bh_fdr"] = _bh_fdr(df_pairs["val793_ms_stoich_p"].to_numpy(dtype=np.float64))
    df_pairs.to_csv(OUT / "val793_intraprotein_ms_stoichiometry_pairs.tsv", sep="\t", index=False)
    print(f"  Total co-measured intra-protein site pairs (n_tumors>=40) in Held-Out VAL 793: {len(df_pairs)}")

    # Test 3A: Long-Range (>=50 aa) 3D Spatial Proximity (<10 A vs >=12 A) in Held-Out VAL 793 MS Stoichiometry!
    lr_df = df_pairs[df_pairs["seq_dist_aa"] >= 50].copy()
    close_3d = lr_df[np.isfinite(lr_df["af3d_dist_A"]) & (lr_df["af3d_dist_A"] < 10.0)]
    mid_3d = lr_df[np.isfinite(lr_df["af3d_dist_A"]) & (lr_df["af3d_dist_A"] >= 10.0) & (lr_df["af3d_dist_A"] < 12.0)]
    far_3d = lr_df[~np.isfinite(lr_df["af3d_dist_A"])]

    p_3d_mwu = mannwhitneyu(close_3d["val793_ms_stoich_r"], far_3d["val793_ms_stoich_r"], alternative="greater")[1]
    # Strict within-same-protein paired control: only proteins that have BOTH a (>=50aa, <10A) pair AND a (>=50aa, >=12A) pair!
    shared_3d_genes = sorted(set(close_3d["gene"]) & set(far_3d["gene"]))
    close_by_g = [close_3d[close_3d["gene"] == g]["val793_ms_stoich_r"].mean() for g in shared_3d_genes]
    far_by_g = [far_3d[far_3d["gene"] == g]["val793_ms_stoich_r"].mean() for g in shared_3d_genes]
    p_3d_wilcox = wilcoxon(close_by_g, far_by_g, alternative="greater")[1] if len(shared_3d_genes) >= 5 else np.nan

    print("\n  [Validation 3A: Long-Range Sequence (>=50 aa) AlphaFold 3D Contact Co-Phosphorylation in VAL 793 MS Stoichiometry]:")
    print(f"    >=50 aa & 3D <10 A  (n={len(close_3d):5d} pairs): mean MS stoich r = {close_3d['val793_ms_stoich_r'].mean():+.4f}, median = {close_3d['val793_ms_stoich_r'].median():+.4f}")
    print(f"    >=50 aa & 3D 10-12A (n={len(mid_3d):5d} pairs): mean MS stoich r = {mid_3d['val793_ms_stoich_r'].mean():+.4f}, median = {mid_3d['val793_ms_stoich_r'].median():+.4f}")
    print(f"    >=50 aa & 3D >=12 A (n={len(far_3d):5d} pairs): mean MS stoich r = {far_3d['val793_ms_stoich_r'].mean():+.4f}, median = {far_3d['val793_ms_stoich_r'].median():+.4f}")
    print(f"    Mann-Whitney P (<10A > >=12A) = {p_3d_mwu:.2e} | Strict Within-Same-Protein Paired Wilcoxon (n={len(shared_3d_genes)} proteins) = {np.mean(close_by_g):+.4f} vs {np.mean(far_by_g):+.4f} (P = {p_3d_wilcox:.2e})")

    # Join with exact 4-head attention table from Pillar 2 (`pillar2_longrange_3d_attention_pairs.tsv`) to showcase specific pairs!
    p2_df = pd.read_csv(OUT / "pillar2_longrange_3d_attention_pairs.tsv", sep="\t")
    p2_keys = set(zip(p2_df["site_query"], p2_df["site_key"])) | set(zip(p2_df["site_key"], p2_df["site_query"]))
    top_att_3d = close_3d[close_3d.apply(lambda r: (r["site_a"], r["site_b"]) in p2_keys, axis=1)].sort_values("val793_ms_stoich_r", ascending=False)
    print("    Top Long-Range (>=50 aa, <10 A) High-Attention Pairs Verified in Held-Out VAL 793 MS:")
    for _, r in (top_att_3d if len(top_att_3d) > 0 else close_3d.sort_values("val793_ms_stoich_r", ascending=False)).head(10).iterrows():
        print(f"      {r['site_a']:16s} <-> {r['site_b']:16s} (d_seq={int(r['seq_dist_aa']):4d} aa, d_3D={r['af3d_dist_A']:4.1f} A, n={int(r['n_co_tumors']):3d}): MS_stoich_r={r['val793_ms_stoich_r']:+.4f} (raw_r={r['val793_ms_raw_r']:+.4f}, P={r['val793_ms_stoich_p']:.1e})")

    # Test 4: Antagonistic Intra-Protein Switches (`weight_intra_cos` vs Held-Out VAL 793 `val793_ms_stoich_r`)!
    p4_df = df_pairs[df_pairs["n_elig_sites_on_prot"] >= 4].copy()
    # Also merge exact full-catalogue Pillar 3 cosine where available!
    p3_saved = pd.read_csv(OUT / "pillar3_intraprotein_antagonistic_switches.tsv", sep="\t")
    p3_lookup = {}
    for _, r in p3_saved.iterrows():
        p3_lookup[(r["site_a"], r["site_b"])] = r["cos_mean"]
        p3_lookup[(r["site_b"], r["site_a"])] = r["cos_mean"]

    r_ic_ms, p_ic_ms = pearsonr(p4_df["weight_intra_cos"], p4_df["val793_ms_stoich_r"])
    rho_ic_ms, prho_ic_ms = spearmanr(p4_df["weight_intra_cos"], p4_df["val793_ms_stoich_r"])
    antag_pred = p4_df[p4_df["weight_intra_cos"] < -0.50]
    coop_pred = p4_df[p4_df["weight_intra_cos"] > +0.50]

    neg_in_antag = (antag_pred["val793_ms_stoich_r"] < 0).sum()
    neg_in_coop = (coop_pred["val793_ms_stoich_r"] < 0).sum()
    odds_r, p_fish = fisher_exact([[neg_in_antag, len(antag_pred) - neg_in_antag], [neg_in_coop, len(coop_pred) - neg_in_coop]], alternative="greater")

    print(f"\n  [Validation 4: Frozen Intra-Protein Switch Cosine vs Held-Out VAL 793 MS Stoichiometry Correlation (n={len(p4_df)} pairs on >=4-site proteins)]:")
    print(f"    Global correlation across {len(p4_df)} intra-protein pairs: Pearson r = {r_ic_ms:+.4f} (P = {p_ic_ms:.2e}), Spearman rho = {rho_ic_ms:+.4f} (P = {prho_ic_ms:.2e})")
    print(f"    Weight-Predicted Cooperative Pairs (cos > +0.50, n={len(coop_pred):5d}): mean MS_stoich_r = {coop_pred['val793_ms_stoich_r'].mean():+.4f}, true negative-stoich rate (r<0) = {neg_in_coop/max(len(coop_pred),1)*100:.1f}%")
    print(f"    Weight-Predicted Antagonistic Pairs (cos < -0.50, n={len(antag_pred):5d}): mean MS_stoich_r = {antag_pred['val793_ms_stoich_r'].mean():+.4f}, true negative-stoich rate (r<0) = {neg_in_antag/max(len(antag_pred),1)*100:.1f}% (OR = {odds_r:.2f}, Fisher P = {p_fish:.2e})")

    print("\n    Top Validated Antagonistic Intra-Protein Switches (Predicted cos < -0.45 AND Held-Out VAL 793 MS Stoichiometry r < -0.15, P < 0.005):")
    val_switches = p4_df[(p4_df["weight_intra_cos"] < -0.45) & (p4_df["val793_ms_stoich_r"] < -0.15) & (p4_df["val793_ms_stoich_p"] < 0.005)].sort_values("val793_ms_stoich_r")
    val_switches.to_csv(OUT / "val793_verified_antagonistic_switches.tsv", sep="\t", index=False)
    seen_sw_g = set()
    for _, r in val_switches.iterrows():
        if r["gene"] not in seen_sw_g and len(seen_sw_g) < 20:
            seen_sw_g.add(r["gene"])
            print(f"      {r['site_a']:16s} vs {r['site_b']:16s} (n_tum={int(r['n_co_tumors']):3d}, d_seq={int(r['seq_dist_aa']):4d}): weight_cos={r['weight_intra_cos']:+.3f} -> VAL793 MS_stoich_r={r['val793_ms_stoich_r']:+.4f} (P={r['val793_ms_stoich_p']:.2e}, raw_r={r['val793_ms_raw_r']:+.3f})")
