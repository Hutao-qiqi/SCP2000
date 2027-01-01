#!/usr/bin/env python3
"""Step 3: Paired Multi-omics Validation Anchor across all 82 cohorts in 4_paired_multiomics.

Evaluates frozen v1.0 Atlas predictions (.h5) against measured site-resolved phosphoproteomics
(and global proteomics where only global proteome exists), strictly stratified by:
  1. Exposure / Independence status:
       - Unseen_External_Cohort (0 training donors in cohort)
       - Unseen_NAT_Normal (normal adjacent tissue; 0 CPTAC NAT exposure in v1.0 training)
       - Heldout_VAL_DEV_Subsets (held-out donors within multi-split studies)
       - FIT_Training_Overlap (training donors, reported separately as reference ceiling check)
  2. Cohort & Tissue / Cancer type
  3. Site Support Strata:
       - S0 observation depth bins (36-199, 200-499, 500-999, >=1000 FIT observations)
       - S0 overall (28,322 sites), S1 (4,753 sites), S2 (26 sites), Pretrain_only (100,012 sites)
       - Residue type (pS, pT, pY)
  4. Kinase-level substrate activity fidelity (KSEA >=10 substrates: v1_0 vs F vs kinase mRNA)
"""
import json
import os
import re
import sqlite3
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP2000_DATA_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT")
ATLAS_WS = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP2000_DATA_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT") / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0")
INDEX_TSV = ATLAS_WS / "ATLAS_INDEX_FULL.tsv"
BULK_TREE = ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/4_paired_multiomics"
PAIRED_ROOT = ROOT / "01_data/02_processed/bulk/multi_omics/paired_cohorts"
DB_PATH = ROOT / "01_data/03_results/atlas/database/atlas.sqlite"
SITE_AXIS = ROOT / "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv"
AXES_JSON = ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json"
V4_DIR = ROOT / "experiments/paper_materials_20261116/baselines_v4split"
PARENT_MAP = ROOT / "experiments/bulk/scp2000_release_20261020/results/scp2000/shared/parent_mapping.tsv"
ANNOTATION = ROOT / "experiments/atlas/atlas_bulk_phospho_complete_20261024/results/runs/full_v2/site_annotation.tsv"
PRIOR = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OUT_DIR = ROOT / "experiments/bulk/atlas_discovery_20261125/03_paired_multiomics_anchor"


def fast_col_pcc(X, Y, min_n=6):
    """Per-column Pearson r across rows where both X and Y are finite (require >= min_n rows)."""
    ok = np.isfinite(X) & np.isfinite(Y)
    n = ok.sum(axis=0)
    valid = n >= min_n
    r = np.full(X.shape[1], np.nan, dtype=np.float64)
    if not valid.any():
        return r, n
    Xv = np.where(ok[:, valid], X[:, valid], 0.0).astype(np.float64)
    Yv = np.where(ok[:, valid], Y[:, valid], 0.0).astype(np.float64)
    nv = n[valid].astype(np.float64)
    mx = Xv.sum(axis=0) / nv
    my = Yv.sum(axis=0) / nv
    dx = np.where(ok[:, valid], Xv - mx, 0.0)
    dy = np.where(ok[:, valid], Yv - my, 0.0)
    vx = (dx * dx).sum(axis=0)
    vy = (dy * dy).sum(axis=0)
    good = (vx > 1e-12) & (vy > 1e-12)
    rv = np.full(Xv.shape[1], np.nan, dtype=np.float64)
    rv[good] = (dx[:, good] * dy[:, good]).sum(axis=0) / np.sqrt(vx[good] * vy[good])
    r[valid] = rv
    return r, n


def build_site_and_kinase_maps():
    sa = pd.read_csv(SITE_AXIS, sep="\t")
    site_keys = sa["site_key"].astype(str).to_numpy()
    key_to_col = {k: i for i, k in enumerate(site_keys)}
    aa_arr = sa["expected_aa"].astype(str).to_numpy()

    axes = json.loads(AXES_JSON.read_text())
    tier_arr = np.full(len(site_keys), "Pretrain_only", dtype=object)
    obs_arr = np.zeros(len(site_keys), dtype=np.int32)
    parent_sym_arr = np.full(len(site_keys), "", dtype=object)
    for c, tr, fo, ps in zip(axes["cols"], axes["tier"], axes["fit_observations"], axes["parent_symbol"]):
        ci = int(c)
        tier_arr[ci] = str(tr)
        obs_arr[ci] = int(fo)
        parent_sym_arr[ci] = str(ps)

    support_bin = np.full(len(site_keys), "Pretrain_only (0 FIT obs)", dtype=object)
    for i in range(len(site_keys)):
        tr = tier_arr[i]
        fo = obs_arr[i]
        if tr == "S0":
            if fo >= 1000:
                support_bin[i] = "S0_very_high (>=1000 obs)"
            elif fo >= 500:
                support_bin[i] = "S0_high (500-999 obs)"
            elif fo >= 200:
                support_bin[i] = "S0_medium (200-499 obs)"
            else:
                support_bin[i] = "S0_low (36-199 obs)"
        elif tr == "S1":
            support_bin[i] = "S1_heldout_on_measured_prot"
        elif tr == "S2":
            support_bin[i] = "S2_unmeasured_prot"

    # Gene:AApos -> axis col
    pm = pd.read_csv(PARENT_MAP, sep="\t", dtype=str)
    acc2gene = dict(zip(pm["accession"].astype(str), pm["protein_entity"].astype(str)))
    gene_site_to_col = {}
    for col_i, sk in enumerate(site_keys):
        acc, pos = sk.split(":", 1)
        g = acc2gene.get(acc, "")
        if g:
            gene_site_to_col.setdefault(f"{g}:{pos}", col_i)
    if ANNOTATION.exists():
        ann = pd.read_csv(ANNOTATION, sep="\t", dtype=str, usecols=["key", "UniProt", "gene", "residue"])
        for acc, gene, res, key in zip(ann.UniProt.fillna(""), ann.gene.fillna(""), ann.residue.fillna(""), ann.key.fillna("")):
            if key in key_to_col:
                g = acc2gene.get(acc) or gene
                if g and res:
                    gene_site_to_col.setdefault(f"{g}:{res}", key_to_col[key])

    # Kinase -> substrate axis cols (F1 prior)
    pr = pd.read_csv(PRIOR, sep="\t", dtype=str)
    pr = pr[pr.has_site.str.lower().eq("true")]
    kin_edges = {}
    for k, g, s in zip(pr.kinase_gene, pr.substrate_gene, pr.substrate_site.str.strip()):
        ci = gene_site_to_col.get(f"{g}:{s}")
        if ci is not None:
            kin_edges.setdefault(k, set()).add(ci)
    kin_edges = {k: np.array(sorted(v), dtype=np.int32) for k, v in kin_edges.items() if len(v) >= 10}

    return {
        "site_keys": site_keys,
        "key_to_col": key_to_col,
        "gene_site_to_col": gene_site_to_col,
        "acc2gene": acc2gene,
        "aa_arr": aa_arr,
        "tier_arr": tier_arr,
        "obs_arr": obs_arr,
        "support_bin": support_bin,
        "axes": axes,
        "kin_edges": kin_edges,
    }


def map_native_phospho_features(matrix_id, feat_ids, target_ids, osi_map, key_to_col, gene_site_to_col):
    """Map features of a native.h5 phosphosite group onto 133,113 SITE_AXIS columns."""
    f2col = {}
    if matrix_id in osi_map:
        for fi, sk in osi_map[matrix_id]:
            if sk in key_to_col:
                f2col[fi] = key_to_col[sk]

    pat_up = re.compile(r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}):([STY]\d+)")
    pat_gs1 = re.compile(r"^([A-Za-z0-9_-]+)[|;:]([STY]\d+);?$")
    pat_gs2 = re.compile(r"^([A-Za-z0-9-]+)_ENSP\d+.*?_([STY]\d+)$")

    for fi in range(len(feat_ids)):
        if fi in f2col:
            continue
        tid = str(target_ids[fi]).strip() if target_ids is not None and fi < len(target_ids) else ""
        if tid and "|" in tid:
            g, pos = tid.split("|", 1)
            c = gene_site_to_col.get(f"{g}:{pos}")
            if c is not None:
                f2col[fi] = c
                continue
        fid = str(feat_ids[fi]).strip()
        m1 = pat_up.search(fid)
        if m1:
            sk = f"{m1.group(1)}:{m1.group(2)}"
            if sk in key_to_col:
                f2col[fi] = key_to_col[sk]
                continue
        m2 = pat_gs1.match(fid)
        if m2:
            c = gene_site_to_col.get(f"{m2.group(1)}:{m2.group(2)}")
            if c is not None:
                f2col[fi] = c
                continue
        m3 = pat_gs2.match(fid)
        if m3:
            c = gene_site_to_col.get(f"{m3.group(1)}:{m3.group(2)}")
            if c is not None:
                f2col[fi] = c
                continue
    return f2col


def ksea_scores(Mat_centered, kin_edges, min_subs=10):
    """Per-sample KSEA z-scores across mapped substrate columns where Mat_centered is already site-centered across samples."""
    ok = np.isfinite(Mat_centered)
    x0 = np.where(ok, Mat_centered, 0.0)
    m_all = ok.sum(axis=1)
    mean_all = x0.sum(axis=1) / np.maximum(m_all, 1)
    sd_all = np.sqrt(np.maximum((x0 * x0).sum(axis=1) / np.maximum(m_all, 1) - mean_all * mean_all, 1e-12))
    out = {}
    for kin, cols in kin_edges.items():
        mk = ok[:, cols].sum(axis=1)
        if (mk >= min_subs).sum() < 6:
            continue
        zk = (x0[:, cols].sum(axis=1) / np.maximum(mk, 1) - mean_all) * np.sqrt(mk) / sd_all
        zk[mk < min_subs] = np.nan
        out[kin] = zk
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    maps = build_site_and_kinase_maps()
    axes = maps["axes"]
    idx = pd.read_csv(INDEX_TSV, sep="\t")
    pm_df = idx[idx["category"] == "4_paired_multiomics"].copy().reset_index(drop=True)

    # Load SQLite product/matrix/site_identity lookup
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    phos_mats = pd.read_sql_query("""
        SELECT m.matrix_id, m.product_id, p.study_id, p.native_path, s.cancer,
               m.h5_group, m.assay_type, m.feature_level, m.n_rows, m.n_features
        FROM omics_matrix m
        JOIN omics_product p ON m.product_id = p.product_id
        JOIN omics_study s ON p.study_id = s.study_id
        WHERE m.assay_type = 'ms_phosphoproteome' AND m.matrix_role = 'primary'
    """, con)
    prot_mats = pd.read_sql_query("""
        SELECT m.matrix_id, m.product_id, p.study_id, p.native_path, s.cancer, m.h5_group, m.n_rows, m.n_features
        FROM omics_matrix m
        JOIN omics_product p ON m.product_id = p.product_id
        JOIN omics_study s ON p.study_id = s.study_id
        WHERE m.assay_type = 'ms_global_proteome' AND m.matrix_role = 'primary'
    """, con)
    all_prods = pd.read_sql_query("SELECT product_id, study_id, native_path FROM omics_product", con)
    osi_df = pd.read_sql_query("""
        SELECT matrix_id, feature_index, canonical_accession, residue, canonical_position
        FROM omics_site_identity
        WHERE canonical_accession IS NOT NULL AND residue IS NOT NULL AND canonical_position IS NOT NULL
    """, con)
    src_rows = pd.read_sql_query("""
        SELECT product_id, row_index, patient_id, source_label, tissue_class, existing_training
        FROM omics_source_row
    """, con)
    con.close()

    osi_map = {}
    for r in osi_df.itertuples(index=False):
        sk = f"{r.canonical_accession}:{r.residue}{int(r.canonical_position)}"
        osi_map.setdefault(r.matrix_id, []).append((int(r.feature_index), sk))

    # Build v4split donor lookup (tumor-only standardized 33,101-site matrices)
    print("Loading v4split truth matrices...", flush=True)
    v4_arrays = {
        "FIT": np.load(V4_DIR / "inputs/fit_target.npy", mmap_mode="r"),
        "DEV": np.load(V4_DIR / "inputs/dev_target.npy", mmap_mode="r"),
        "VAL": np.load(V4_DIR / "eval/val_truth.npy", mmap_mode="r"),
        "EXT": np.load(V4_DIR / "eval/ext_truth.npy", mmap_mode="r"),
    }
    v4_cols = np.asarray(axes["cols"], dtype=np.int32)
    v4_donor_map = {}  # donor_short -> (split, study, row_idx)
    fit_donor_set = set()
    heldout_donor_set = set()
    for sp, key in [("FIT", "fit_ids"), ("DEV", "dev_ids"), ("VAL", "val_ids"), ("EXT", "ext_ids")]:
        for ri, full_id in enumerate(axes[key]):
            st, dn = full_id.split(":", 1)
            v4_donor_map[dn] = (sp, st, ri)
            if sp == "FIT":
                fit_donor_set.add(dn)
            else:
                heldout_donor_set.add(dn)

    # Explicit companion mapping for CPTAC/external studies
    companion_study_map = {
        "PDC000439": "PDC000441",
        "PDC000446": "PDC000448",
        "PDC000464": "PDC000465",
        "PDC000489": "PDC000490",
        "PDC000614": "PDC000615",
        "PDC000735": "PDC000742",
        "PDC000736": "PDC000743",
        "lung_soltis2022": "APOLLO_LUAD",
    }

    inventory_rows = []
    eval_records = []  # per-(cohort, exposure_subset) phospho evaluation
    site_stratum_records = []
    kinase_records = []
    proteome_anchor_rows = []

    for idx_i, crow in pm_df.iterrows():
        cid = crow["cohort_id"]
        parts = cid.split(".")
        mid = parts[1]
        sub_type = parts[2] if len(parts) >= 3 else "unspecified"
        is_normal_cohort = sub_type.lower() == "normal"

        s_tsv = pd.read_csv(BULK_TREE / cid / "samples.tsv", sep="\t")
        n_samp = len(s_tsv)

        # Extract per-row candidate sample & donor keys
        row_donors = []
        row_sids = []
        for _, sr in s_tsv.iterrows():
            sid = str(sr.get("h5_sample_id") if pd.notna(sr.get("h5_sample_id", np.nan)) else sr["sample_id"])
            dn = ""
            for dc in ["donor_id", "patient_id", "source_sample_id", "sample_id"]:
                if dc in sr and pd.notna(sr[dc]) and str(sr[dc]).strip():
                    dn = str(sr[dc]).split(":")[-1].strip()
                    break
            row_sids.append(sid)
            row_donors.append(dn)

        # 1. Try native.h5 phosphosite (direct mid or study_id sibling product)
        base_mid = mid.split("_rna")[0]
        cand_prods = []
        if (PAIRED_ROOT / mid / "matrices" / f"{mid}.native.h5").exists():
            cand_prods.append(mid)
        if base_mid != mid and (PAIRED_ROOT / base_mid / "matrices" / f"{base_mid}.native.h5").exists():
            cand_prods.append(base_mid)
        # Check study siblings in omics_product
        st_match = all_prods[(all_prods["product_id"].isin([mid, base_mid])) | (all_prods["study_id"].isin([mid, base_mid]))]
        if len(st_match) > 0:
            st_ids = set(st_match["study_id"])
            sibs = phos_mats[phos_mats["study_id"].isin(st_ids)]["product_id"].tolist()
            for sb in sibs:
                if sb not in cand_prods:
                    cand_prods.append(sb)
        if base_mid in companion_study_map and companion_study_map[base_mid] not in cand_prods:
            cand_prods.append(companion_study_map[base_mid])

        used_source = "none"
        matched_pairs = []  # (cohort_row_idx, phos_row_idx, split_tag)
        Y_measured_axis = None
        phos_prod_used = ""

        for cp in cand_prods:
            nh5_p = PAIRED_ROOT / cp / "matrices" / f"{cp}.native.h5"
            if not nh5_p.exists():
                continue
            with h5py.File(nh5_p, "r") as hf:
                if "phosphosite" not in hf:
                    continue
                p_sids = hf["sample_id"].asstr()[:]
                p_dids = hf["donor_id"].asstr()[:] if "donor_id" in hf else p_sids
                avail = hf["phosphosite"]["measurement_availability"][:] if "measurement_availability" in hf["phosphosite"] else np.ones(len(p_sids), dtype=bool)
                fids = hf["phosphosite"]["feature_id"].asstr()[:]
                tids = hf["phosphosite"]["target_id"].asstr()[:] if "target_id" in hf["phosphosite"] else None

                # Lookup tissue_class from src_rows if available
                sub_sr = src_rows[src_rows["product_id"] == cp]
                row_tclass = dict(zip(sub_sr["row_index"], sub_sr["tissue_class"])) if len(sub_sr) else {}

                sid_lookup = {s: i for i, s in enumerate(p_sids) if avail[i]}
                did_lookup = {}
                for i, d in enumerate(p_dids):
                    if not avail[i]:
                        continue
                    tc = row_tclass.get(i, "")
                    if is_normal_cohort and tc and "tumor" in tc.lower() and "normal" not in tc.lower():
                        continue
                    if (not is_normal_cohort) and sub_type.lower() == "tumor" and tc and "normal" in tc.lower():
                        continue
                    did_lookup.setdefault(str(d).split(":")[-1], i)

                pairs = []
                for cri, (rsid, rdn) in enumerate(zip(row_sids, row_donors)):
                    pri = sid_lookup.get(rsid)
                    if pri is None and rdn:
                        pri = did_lookup.get(rdn)
                    if pri is not None:
                        if is_normal_cohort:
                            stag = "Unseen_NAT_Normal"
                        elif rdn in fit_donor_set:
                            stag = "FIT_Training_Overlap"
                        elif rdn in heldout_donor_set:
                            stag = "Heldout_VAL_DEV"
                        else:
                            stag = "Unseen_External_or_Unexposed"
                        pairs.append((cri, pri, stag))

                if len(pairs) >= 6:
                    pm_row = phos_mats[phos_mats["product_id"] == cp]
                    mat_id = pm_row["matrix_id"].iloc[0] if len(pm_row) else ""
                    f2col = map_native_phospho_features(mat_id, fids, tids, osi_map, maps["key_to_col"], maps["gene_site_to_col"])
                    if len(f2col) >= 100:
                        val_mat = hf["phosphosite"]["value"][:]
                        obs_mat = hf["phosphosite"]["observed"][:] if "observed" in hf["phosphosite"] else np.isfinite(val_mat)
                        val_mat = np.where(obs_mat, val_mat, np.nan)
                        pris = [p[1] for p in pairs]
                        Y_sub = val_mat[pris]
                        Y_axis = np.full((len(pairs), 133113), np.nan, dtype=np.float32)
                        # Map features onto 133,113 axis (if multiple features map to same single site, take first single-site or nanmean)
                        col_buckets = {}
                        for fi, col_i in f2col.items():
                            col_buckets.setdefault(col_i, []).append(fi)
                        for col_i, fis in col_buckets.items():
                            if len(fis) == 1:
                                Y_axis[:, col_i] = Y_sub[:, fis[0]]
                            else:
                                Y_axis[:, col_i] = np.nanmean(Y_sub[:, fis], axis=1)
                        Y_measured_axis = Y_axis
                        matched_pairs = pairs
                        used_source = f"native_h5:{cp}"
                        phos_prod_used = cp
                        break

        # 2. Fallback to v4split 33,101-site tumor truth for tumor cohorts (e.g. PDC000439->441, 446->448, 464->465, 489->490, 614->615, lung_soltis2022)
        if Y_measured_axis is None and not is_normal_cohort:
            pairs_v4 = []
            for cri, rdn in enumerate(row_donors):
                if rdn in v4_donor_map:
                    sp, st_v4, ri_v4 = v4_donor_map[rdn]
                    stag = "FIT_Training_Overlap" if sp == "FIT" else ("Unseen_External_or_Unexposed" if sp == "EXT" else "Heldout_VAL_DEV")
                    pairs_v4.append((cri, sp, ri_v4, stag, st_v4))
            if len(pairs_v4) >= 6:
                Y_axis = np.full((len(pairs_v4), 133113), np.nan, dtype=np.float32)
                for out_i, (_, sp, ri_v4, _, _) in enumerate(pairs_v4):
                    Y_axis[out_i, v4_cols] = v4_arrays[sp][ri_v4]
                Y_measured_axis = Y_axis
                matched_pairs = [(p[0], p[2], p[3]) for p in pairs_v4]
                used_source = f"v4split_33101:{pairs_v4[0][4]}"
                phos_prod_used = pairs_v4[0][4]

        # Evaluate Phosphoproteome Consistency if Y_measured_axis available
        if Y_measured_axis is not None:
            cris = [p[0] for p in matched_pairs]
            stags = np.array([p[2] for p in matched_pairs])
            with h5py.File(crow["h5_path"], "r") as hf_pred:
                V_all = hf_pred["v1_0"][:][cris]
                F_all = hf_pred["F"][:][cris]

            n_mapped_sites = int((np.isfinite(Y_measured_axis).sum(axis=0) >= 6).sum())
            inventory_rows.append({
                "cohort_id": cid, "resolved_cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                "tissue_subtype": sub_type, "n_samples_cohort": n_samp,
                "validation_modality": "measured_phosphoproteome",
                "truth_source": used_source, "n_paired_samples": len(matched_pairs),
                "n_evaluable_sites_min6": n_mapped_sites,
                "n_unseen_or_heldout": int((stags != "FIT_Training_Overlap").sum()),
                "n_fit_overlap": int((stags == "FIT_Training_Overlap").sum()),
            })

            # Evaluate on: (A) All paired samples in cohort (if pure unseen/heldout or overall), AND (B) each split subset with >=6 samples
            subsets_to_run = [("ALL_COHORT", np.arange(len(matched_pairs)))]
            for utag in sorted(set(stags)):
                sub_mask = np.where(stags == utag)[0]
                if len(sub_mask) >= 6:
                    subsets_to_run.append((utag, sub_mask))

            for subset_label, r_idx in subsets_to_run:
                Vp = V_all[r_idx]
                Fp = F_all[r_idx]
                Ym = Y_measured_axis[r_idx]
                r_v10, n_obs = fast_col_pcc(Vp, Ym, min_n=6)
                r_F, _ = fast_col_pcc(Fp, Ym, min_n=6)
                ok_r = np.isfinite(r_v10) & np.isfinite(r_F)
                if ok_r.sum() < 20:
                    continue

                delta_r = r_v10 - r_F
                # Kinase-level KSEA evaluation (on centered matrices across r_idx)
                Yc = Ym - np.nanmean(Ym, axis=0, keepdims=True)
                Vc = Vp - np.nanmean(Vp, axis=0, keepdims=True)
                Fc = Fp - np.nanmean(Fp, axis=0, keepdims=True)
                ky = ksea_scores(Yc, maps["kin_edges"], min_subs=10)
                kv = ksea_scores(Vc, maps["kin_edges"], min_subs=10)
                kf = ksea_scores(Fc, maps["kin_edges"], min_subs=10)
                kin_rv, kin_rf = [], []
                for kn in sorted(set(ky) & set(kv) & set(kf)):
                    ok_k = np.isfinite(ky[kn]) & np.isfinite(kv[kn]) & np.isfinite(kf[kn])
                    if ok_k.sum() >= 6 and np.std(ky[kn][ok_k]) > 1e-9:
                        rv_k = float(stats.pearsonr(kv[kn][ok_k], ky[kn][ok_k])[0])
                        rf_k = float(stats.pearsonr(kf[kn][ok_k], ky[kn][ok_k])[0])
                        kin_rv.append(rv_k)
                        kin_rf.append(rf_k)
                        if subset_label != "ALL_COHORT":
                            kinase_records.append({
                                "cohort_id": cid, "cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                                "tissue_subtype": sub_type, "exposure_stratum": subset_label,
                                "n_samples": len(r_idx), "kinase": kn,
                                "r_v10_vs_measured": round(rv_k, 5),
                                "r_F_vs_measured": round(rf_k, 5),
                                "delta_r_over_F": round(rv_k - rf_k, 5),
                            })

                eval_records.append({
                    "cohort_id": cid,
                    "cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                    "tissue_subtype": sub_type,
                    "truth_source": used_source,
                    "exposure_stratum": subset_label,
                    "n_samples": len(r_idx),
                    "n_sites_evaluated": int(ok_r.sum()),
                    "median_site_r_v10": round(float(np.nanmedian(r_v10[ok_r])), 5),
                    "mean_site_r_v10": round(float(np.nanmean(r_v10[ok_r])), 5),
                    "median_site_r_F": round(float(np.nanmedian(r_F[ok_r])), 5),
                    "median_delta_r_over_F": round(float(np.nanmedian(delta_r[ok_r])), 5),
                    "frac_sites_v10_gt_F": round(float((delta_r[ok_r] > 0).mean()), 4),
                    "frac_sites_r_gt_030": round(float((r_v10[ok_r] > 0.30).mean()), 4),
                    "n_kinases_min10": len(kin_rv),
                    "median_kinase_r_v10": round(float(np.median(kin_rv)), 5) if kin_rv else np.nan,
                    "median_kinase_r_F": round(float(np.median(kin_rf)), 5) if kin_rf else np.nan,
                    "median_kinase_delta_over_F": round(float(np.median(np.array(kin_rv) - np.array(kin_rf))), 5) if kin_rv else np.nan,
                })

                if subset_label != "ALL_COHORT":
                    # Record stratified metrics by site tier, support bin, and residue
                    for s_type, arr_lbl in [
                        ("site_tier", maps["tier_arr"]),
                        ("support_bin", maps["support_bin"]),
                        ("residue", maps["aa_arr"]),
                    ]:
                        for grp_val in np.unique(arr_lbl[ok_r]):
                            m_g = ok_r & (arr_lbl == grp_val)
                            if m_g.sum() >= 5:
                                site_stratum_records.append({
                                    "cohort_id": cid,
                                    "cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                                    "tissue_subtype": sub_type,
                                    "exposure_stratum": subset_label,
                                    "n_samples": len(r_idx),
                                    "stratum_axis": s_type,
                                    "stratum_value": str(grp_val),
                                    "n_sites": int(m_g.sum()),
                                    "median_r_v10": round(float(np.nanmedian(r_v10[m_g])), 5),
                                    "mean_r_v10": round(float(np.nanmean(r_v10[m_g])), 5),
                                    "median_r_F": round(float(np.nanmedian(r_F[m_g])), 5),
                                    "median_delta_over_F": round(float(np.nanmedian(delta_r[m_g])), 5),
                                    "frac_v10_gt_F": round(float((delta_r[m_g] > 0).mean()), 4),
                                })
            continue

        # 3. Check if paired Global Proteome exists (validate F baseline vs measured protein!)
        prot_done = False
        for cp in [mid, base_mid]:
            nh5_p = PAIRED_ROOT / cp / "matrices" / f"{cp}.native.h5"
            if nh5_p.exists():
                with h5py.File(nh5_p, "r") as hf:
                    if "protein" in hf:
                        p_sids = hf["sample_id"].asstr()[:]
                        avail = hf["protein"]["measurement_availability"][:] if "measurement_availability" in hf["protein"] else np.ones(len(p_sids), dtype=bool)
                        tids = hf["protein"]["target_id"].asstr()[:]
                        sid_map = {s: i for i, s in enumerate(p_sids) if avail[i]}
                        pairs_p = [(cri, sid_map[rsid]) for cri, rsid in enumerate(row_sids) if rsid in sid_map]
                        if len(pairs_p) >= 6:
                            # Pick first S0 site per gene to represent predicted F for that protein
                            gene_to_prot_fi = {}
                            for fi, g in enumerate(tids):
                                if g:
                                    gene_to_prot_fi.setdefault(str(g), fi)
                            gene_to_fcol = {}
                            for col_i, sk in enumerate(maps["site_keys"][:33101]):
                                acc = sk.split(":", 1)[0]
                                g = maps["acc2gene"].get(acc, "")
                                if g in gene_to_prot_fi and g not in gene_to_fcol:
                                    gene_to_fcol[g] = col_i
                            common_g = sorted(gene_to_fcol.keys())
                            if len(common_g) >= 50:
                                p_mat = hf["protein"]["value"][:][[x[1] for x in pairs_p]][:, [gene_to_prot_fi[g] for g in common_g]]
                                with h5py.File(crow["h5_path"], "r") as hf_pred:
                                    f_mat = hf_pred["F"][:][[x[0] for x in pairs_p]][:, [gene_to_fcol[g] for g in common_g]]
                                rp, _ = fast_col_pcc(f_mat, p_mat, min_n=6)
                                ok_p = np.isfinite(rp)
                                if ok_p.sum() >= 30:
                                    proteome_anchor_rows.append({
                                        "cohort_id": cid, "cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                                        "tissue_subtype": sub_type, "n_paired_samples": len(pairs_p),
                                        "n_proteins_evaluated": int(ok_p.sum()),
                                        "median_F_vs_protein_r": round(float(np.nanmedian(rp[ok_p])), 5),
                                        "mean_F_vs_protein_r": round(float(np.nanmean(rp[ok_p])), 5),
                                        "frac_r_gt_030": round(float((rp[ok_p] > 0.30).mean()), 4),
                                    })
                                    inventory_rows.append({
                                        "cohort_id": cid, "resolved_cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                                        "tissue_subtype": sub_type, "n_samples_cohort": n_samp,
                                        "validation_modality": "measured_global_proteome_only",
                                        "truth_source": f"native_h5_protein:{cp}", "n_paired_samples": len(pairs_p),
                                        "n_evaluable_sites_min6": int(ok_p.sum()),
                                        "n_unseen_or_heldout": len(pairs_p), "n_fit_overlap": 0,
                                    })
                                    prot_done = True
                                    break
                    elif "rppa" in hf:
                        inventory_rows.append({
                            "cohort_id": cid, "resolved_cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                            "tissue_subtype": sub_type, "n_samples_cohort": n_samp,
                            "validation_modality": "measured_rppa_panel",
                            "truth_source": f"native_h5_rppa:{cp}", "n_paired_samples": n_samp,
                            "n_evaluable_sites_min6": 0, "n_unseen_or_heldout": n_samp, "n_fit_overlap": 0,
                        })
                        prot_done = True
                        break
        if not prot_done:
            inventory_rows.append({
                "cohort_id": cid, "resolved_cancer_or_tissue": crow["resolved_cancer_or_tissue"],
                "tissue_subtype": sub_type, "n_samples_cohort": n_samp,
                "validation_modality": "rna_only_or_unmapped_peptide_ptm",
                "truth_source": "no_site_resolved_ptm_or_proteome_matrix", "n_paired_samples": 0,
                "n_evaluable_sites_min6": 0, "n_unseen_or_heldout": n_samp, "n_fit_overlap": 0,
            })

    inv_df = pd.DataFrame(inventory_rows)
    eval_df = pd.DataFrame(eval_records)
    strat_df = pd.DataFrame(site_stratum_records)
    kin_df = pd.DataFrame(kinase_records)
    prot_df = pd.DataFrame(proteome_anchor_rows)

    inv_df.to_csv(OUT_DIR / "PAIRED_82_INVENTORY.tsv", sep="\t", index=False)
    eval_df.to_csv(OUT_DIR / "PHOSPHO_COHORT_CONSISTENCY.tsv", sep="\t", index=False)
    strat_df.to_csv(OUT_DIR / "PHOSPHO_STRATIFIED_BY_SUPPORT_AND_RESIDUE.tsv", sep="\t", index=False)
    kin_df.to_csv(OUT_DIR / "PHOSPHO_KINASE_FIDELITY_PER_COHORT.tsv", sep="\t", index=False)
    prot_df.to_csv(OUT_DIR / "GLOBAL_PROTEOME_F_ANCHOR.tsv", sep="\t", index=False)

    # Summary aggregations
    non_all = eval_df[eval_df["exposure_stratum"] != "ALL_COHORT"]
    by_exp = non_all.groupby("exposure_stratum").agg(
        n_cohort_slices=("cohort_id", "count"),
        total_samples=("n_samples", "sum"),
        median_sites=("n_sites_evaluated", "median"),
        med_site_r_v10=("median_site_r_v10", "median"),
        iqr_site_r_v10=("median_site_r_v10", lambda s: f"{s.quantile(0.25):.3f}-{s.quantile(0.75):.3f}"),
        med_site_r_F=("median_site_r_F", "median"),
        med_delta_r_over_F=("median_delta_r_over_F", "median"),
        med_kinase_r_v10=("median_kinase_r_v10", "median"),
        med_kinase_r_F=("median_kinase_r_F", "median"),
        med_kinase_delta=("median_kinase_delta_over_F", "median"),
    ).reset_index()
    by_exp.to_csv(OUT_DIR / "SUMMARY_BY_EXPOSURE_STRATUM.tsv", sep="\t", index=False)

    by_sup = strat_df.groupby(["exposure_stratum", "stratum_axis", "stratum_value"]).agg(
        n_cohort_slices=("cohort_id", "count"),
        median_n_sites=("n_sites", "median"),
        med_r_v10=("median_r_v10", "median"),
        med_r_F=("median_r_F", "median"),
        med_delta_over_F=("median_delta_over_F", "median"),
        med_frac_v10_gt_F=("frac_v10_gt_F", "median"),
    ).reset_index()
    by_sup.to_csv(OUT_DIR / "SUMMARY_BY_SITE_STRATUM.tsv", sep="\t", index=False)

    by_tis = non_all[non_all["exposure_stratum"] != "FIT_Training_Overlap"].groupby(
        ["cancer_or_tissue", "tissue_subtype", "exposure_stratum"]
    ).agg(
        n_slices=("cohort_id", "count"),
        n_samples=("n_samples", "sum"),
        med_site_r_v10=("median_site_r_v10", "median"),
        med_delta_over_F=("median_delta_r_over_F", "median"),
        med_kinase_r_v10=("median_kinase_r_v10", "median"),
        med_kinase_delta=("median_kinase_delta_over_F", "median"),
    ).reset_index().sort_values("med_site_r_v10", ascending=False)
    by_tis.to_csv(OUT_DIR / "SUMMARY_UNSEEN_BY_TISSUE_AND_CANCER.tsv", sep="\t", index=False)

    print(f"Step 3 finished in {time.time() - t0:.1f}s")
    print("\n=== 82 PAIRED COHORTS INVENTORY BREAKDOWN ===")
    print(inv_df.groupby("validation_modality").agg(
        n_cohorts=("cohort_id", "count"),
        cohort_samples=("n_samples_cohort", "sum"),
        paired_samples=("n_paired_samples", "sum"),
        unseen_or_heldout=("n_unseen_or_heldout", "sum"),
        fit_overlap=("n_fit_overlap", "sum"),
    ).to_string())

    print("\n=== PHOSPHO CONSISTENCY BY EXPOSURE STRATUM ===")
    print(by_exp.to_string(index=False))

    print("\n=== PHOSPHO CONSISTENCY BY SITE SUPPORT & RESIDUE (UNSEEN / HELDOUT) ===")
    print(by_sup[by_sup["exposure_stratum"] != "FIT_Training_Overlap"].to_string(index=False))

    print("\n=== UNSEEN / HELDOUT CONSISTENCY BY TISSUE / CANCER ===")
    print(by_tis.to_string(index=False))

    if len(prot_df) > 0:
        print(f"\n=== GLOBAL PROTEOME F-ANCHOR ({len(prot_df)} cohorts, {prot_df['n_paired_samples'].sum()} samples) ===")
        print(f"Median F vs measured global protein r = {prot_df['median_F_vs_protein_r'].median():.4f} (IQR {prot_df['median_F_vs_protein_r'].quantile(0.25):.4f}-{prot_df['median_F_vs_protein_r'].quantile(0.75):.4f})")


if __name__ == "__main__":
    main()
