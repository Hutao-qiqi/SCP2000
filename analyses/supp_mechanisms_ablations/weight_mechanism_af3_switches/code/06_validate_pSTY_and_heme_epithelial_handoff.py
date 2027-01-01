"""Assesses held-out CPTAC mass spectrometry stoichiometry pairs for medium- and long-range three-dimensional contact gradients and paired within-protein effects, compares tyrosine versus serine/threonine site counts and signaling variance on dual-modified scaffolds, and tests whether FiLM rewiring predicts trans-driver rotation between hematologic and solid epithelial cancers. This links structural and residue-class phosphorylation asymmetry to lineage-specific signaling programs."""
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file
import os
import sys
from pathlib import Path
if __name__ == "__main__" and any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
    raise SystemExit(0)
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")
import csv, importlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr, mannwhitneyu, wilcoxon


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

    # 1. Test 3A/3B on val793_intraprotein_ms_stoichiometry_pairs.tsv
    df_pairs = pd.read_csv(OUT / "val793_intraprotein_ms_stoichiometry_pairs.tsv", sep="\t")

    # Check medium+long range (>=25 aa) 3D contact gradient (<8A, 8-12A, >=12A) in VAL 793 MS stoichiometry!
    m25 = df_pairs[df_pairs["seq_dist_aa"] >= 25]
    c8 = m25[np.isfinite(m25["af3d_dist_A"]) & (m25["af3d_dist_A"] < 8.0)]
    c8_12 = m25[np.isfinite(m25["af3d_dist_A"]) & (m25["af3d_dist_A"] >= 8.0) & (m25["af3d_dist_A"] < 12.0)]
    cfar = m25[~np.isfinite(m25["af3d_dist_A"])]
    p_c8 = mannwhitneyu(c8["val793_ms_stoich_r"], cfar["val793_ms_stoich_r"], alternative="greater")[1]
    p_c12 = mannwhitneyu(pd.concat([c8, c8_12])["val793_ms_stoich_r"], cfar["val793_ms_stoich_r"], alternative="greater")[1]

    print("=== 3D SPATIAL CONTACT GRADIENT (>=25 aa SEQUENCE SEPARATION) IN HELD-OUT VAL 793 MS STOICHIOMETRY ===")
    print(f"  >=25 aa & 3D <8 A   (n={len(c8):5d}): mean MS_stoich_r = {c8['val793_ms_stoich_r'].mean():+.4f}, median = {c8['val793_ms_stoich_r'].median():+.4f} (MWU vs >=12A P = {p_c8:.2e})")
    print(f"  >=25 aa & 3D 8-12 A (n={len(c8_12):5d}): mean MS_stoich_r = {c8_12['val793_ms_stoich_r'].mean():+.4f}, median = {c8_12['val793_ms_stoich_r'].median():+.4f}")
    print(f"  >=25 aa & 3D >=12 A (n={len(cfar):5d}): mean MS_stoich_r = {cfar['val793_ms_stoich_r'].mean():+.4f}, median = {cfar['val793_ms_stoich_r'].median():+.4f} (Combined <12A MWU P = {p_c12:.2e})")

    # Within-same-protein paired test at >=25 aa (<10 A vs >=12 A):
    c10 = m25[np.isfinite(m25["af3d_dist_A"]) & (m25["af3d_dist_A"] < 10.0)]
    sh_g = sorted(set(c10["gene"]) & set(cfar["gene"]))
    v_in = [c10[c10["gene"] == g]["val793_ms_stoich_r"].mean() for g in sh_g]
    v_out = [cfar[cfar["gene"] == g]["val793_ms_stoich_r"].mean() for g in sh_g]
    print(f"  Within-Same-Protein Paired Test (>=25 aa, <10A vs >=12A, n={len(sh_g)} proteins): {np.mean(v_in):+.4f} vs {np.mean(v_out):+.4f} (Wilcoxon P = {wilcoxon(v_in, v_out, alternative='greater')[1]:.3e})")

    # Quantify pTyr vs pSer/pThr asymmetry on proteins with both pY and pS/pT measured in VAL 793 MS:
    # (1) How many pS/pT sites vs pY sites exist per dual-modified scaffold protein?
    # (2) Does pY have higher dynamic signaling variance (MS stoichiometry SD) than pS/pT on the SAME protein?
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes_bl = json.loads((bl_root / "inputs/axes.json").read_text())
    bl_skeys = np.asarray(axes_bl["site_keys"], dtype=str)
    val_y = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y), val_y, np.nan)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)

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
    bl_res = np.array([sk.split(":")[1][0] for sk in bl_skeys], dtype="<U1")

    phos_ws = val_y.copy()
    for s in np.unique(val_st):
        sel = val_st == s
        with np.errstate(all="ignore"):
            phos_ws[sel] -= np.nanmean(phos_ws[sel], axis=0, keepdims=True)

    site_sd = np.nanstd(phos_ws, axis=0)
    obs_n = np.isfinite(phos_ws).sum(axis=0)
    ok_s = obs_n >= 30

    dual_genes = sorted(set(bl_psym[ok_s & (bl_res == "Y")]) & set(bl_psym[ok_s & (bl_res != "Y")]))
    y_sds, st_sds, n_y_list, n_st_list = [], [], [], []
    for g in dual_genes:
        ym = ok_s & (bl_psym == g) & (bl_res == "Y")
        stm = ok_s & (bl_psym == g) & (bl_res != "Y")
        y_sds.append(float(site_sd[ym].mean()))
        st_sds.append(float(site_sd[stm].mean()))
        n_y_list.append(int(ym.sum()))
        n_st_list.append(int(stm.sum()))

    print(f"\n=== pTyr vs pSer/pThr SIGNALING HUB ASYMMETRY ON {len(dual_genes)} DUAL-MODIFIED PROTEINS IN VAL 793 MS ===")
    print(f"  Mean sites per dual-modified protein: pTyr = {np.mean(n_y_list):.2f} vs pSer/pThr = {np.mean(n_st_list):.2f} ({np.mean(n_st_list)/np.mean(n_y_list):.1f}x more S/T sites per protein)")
    print(f"  Within-study MS dynamic SD on the SAME protein: pTyr SD = {np.mean(y_sds):.4f} vs pSer/pThr SD = {np.mean(st_sds):.4f} (Paired Wilcoxon P = {wilcoxon(y_sds, st_sds, alternative='greater')[1]:.2e})")

    # 2. Heme Malignancies (AML + Multiple Myeloma, n=145) vs Solid Epithelial Carcinomas (n=648) Lineage Handoff Test!
    heme_studies = {"adult_aml_china_2025", "adult_aml_tcga44", "multiple_myeloma_2024"}
    is_heme = np.array([s in heme_studies for s in val_st], dtype=bool)
    is_solid = ~is_heme
    print(f"\n=== HEME (n={is_heme.sum()}) vs SOLID EPITHELIAL (n={is_solid.sum()}) LINEAGE HANDOFF IN HELD-OUT VAL 793 ===")

    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    rna_ws = val_rna.copy()
    for s in np.unique(val_st):
        sel = val_st == s
        rna_ws[sel] -= rna_ws[sel].mean(axis=0, keepdims=True)

    # Project onto 16 shared within-study gene expression PCs
    u_all, s_all, vt_all = np.linalg.svd(rna_ws, full_matrices=False)
    z_shared = (rna_ws @ vt_all[:16].T)
    # Standardize z_shared within Heme and within Solid separately so variance differences don't bias cosine!
    z_heme = (z_shared[is_heme] - z_shared[is_heme].mean(0)) / np.maximum(z_shared[is_heme].std(0), 1e-5)
    z_solid = (z_shared[is_solid] - z_shared[is_solid].mean(0)) / np.maximum(z_shared[is_solid].std(0), 1e-5)

    film_df = pd.read_csv(OUT / "pillar5_lineage_film_rewiring_33101.tsv", sep="\t")
    rel_film = film_df["rel_film_mean"].to_numpy()

    heme_solid_rot = np.full(len(bl_skeys), np.nan, dtype=np.float32)
    min_snr = np.full(len(bl_skeys), np.nan, dtype=np.float32)
    for j in range(len(bl_skeys)):
        yh = phos_ws[is_heme, j]
        ys = phos_ws[is_solid, j]
        ok_h = np.isfinite(yh)
        ok_s2 = np.isfinite(ys)
        if ok_h.sum() >= 35 and ok_s2.sum() >= 100:
            yh0 = yh[ok_h] - yh[ok_h].mean()
            ys0 = ys[ok_s2] - ys[ok_s2].mean()
            nh, ns = np.linalg.norm(yh0), np.linalg.norm(ys0)
            if nh > 1e-5 and ns > 1e-5:
                zh = z_heme[ok_h] - z_heme[ok_h].mean(0)
                zs = z_solid[ok_s2] - z_solid[ok_s2].mean(0)
                vh = (zh.T @ yh0) / (np.maximum(np.linalg.norm(zh, axis=0), 1e-5) * nh)
                vs = (zs.T @ ys0) / (np.maximum(np.linalg.norm(zs, axis=0), 1e-5) * ns)
                l_vh, l_vs = np.linalg.norm(vh), np.linalg.norm(vs)
                if l_vh > 0.25 and l_vs > 0.18:
                    cos_hs = float(np.dot(vh, vs) / (l_vh * l_vs))
                    heme_solid_rot[j] = 1.0 - cos_hs
                    min_snr[j] = min(l_vh, l_vs)

    ok_hs = np.flatnonzero(np.isfinite(heme_solid_rot))
    # Residualize rotation on min_snr so SNR cannot confound
    b_s = np.polyfit(min_snr[ok_hs], heme_solid_rot[ok_hs], 1)
    rot_hs_adj = heme_solid_rot[ok_hs] - np.polyval(b_s, min_snr[ok_hs])
    f_hs = rel_film[ok_hs]
    rho_hs, p_hs = spearmanr(f_hs, rot_hs_adj)
    q_hi = f_hs >= np.percentile(f_hs, 80)
    q_lo = f_hs <= np.percentile(f_hs, 20)
    p_hs_mwu = float(mannwhitneyu(rot_hs_adj[q_hi], rot_hs_adj[q_lo], alternative="greater")[1])
    p_w_dual = float(wilcoxon(y_sds, st_sds, alternative="greater")[1])
    p_w_3d = float(wilcoxon(v_in, v_out, alternative="greater")[1])
    fdr_06 = _bh_fdr(np.array([p_c8, p_c12, p_w_3d, p_w_dual, p_hs, p_hs_mwu], dtype=np.float64))
    print(f"  Sites measured in BOTH Heme (>=35 AML/MM) and Solid (>=100 Carcinomas) with SNR gate: n={len(ok_hs)}")
    print(f"  Condition-varying rel_FiLM vs Heme-vs-Solid Trans-Driver Rotation: Spearman rho = {rho_hs:+.4f} (P = {p_hs:.3e}, BH-FDR = {fdr_06[4]:.3e})")
    print(f"  Top 20% FiLM-Rewired Heme-vs-Solid rotation = {heme_solid_rot[ok_hs][q_hi].mean():.4f} vs Bottom 20% Static = {heme_solid_rot[ok_hs][q_lo].mean():.4f} (SNR-adj MWU P = {p_hs_mwu:.3e}, BH-FDR = {fdr_06[5]:.3e})")

    # Also check Top Heme-vs-Solid Flipped Chromatin/TF Sites (cos_hs < -0.2, i.e., rot > 1.2 AND high rel_FiLM)!
    cand_flip = [j for j in ok_hs if heme_solid_rot[j] > 1.15 and rel_film[j] > np.median(rel_film[ok_hs])]
    cand_flip = sorted(cand_flip, key=lambda j: -heme_solid_rot[j] * rel_film[j])
    print("  Top Lineage-Flipped Sites between Hematologic (AML/MM) and Solid Carcinomas in VAL 793 MS:")
    for j in cand_flip[:12]:
        print(f"    {film_df.iloc[j]['site_label']:18s} (TF/Chrom={bool(film_df.iloc[j]['is_tf_or_chromatin'])!s:5s}): rel_FiLM={rel_film[j]:.3f}, Heme-Solid cos={1.0-heme_solid_rot[j]:+.3f}")
