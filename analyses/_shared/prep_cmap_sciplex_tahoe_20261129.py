#!/usr/bin/env python3
"""Preprocesses large-scale chemical and genetic perturbation transcriptomes from sci-Plex3, Replogle genome-wide Perturb-seq, and Tahoe-100M into standardized, pseudobulked expression matrices with pharmacological target annotations. Using compiled MatrixMarket aggregation for scalability, it prepares matched drug and knockdown controls for downstream inference of perturbation-induced kinase signaling responses."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "12")

import gzip
import json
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
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Dict, List, Set, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = _scp2000_raw_cohorts_root()
if not CODE_ROOT.exists():
    CODE_ROOT = Path(__file__).resolve().parents[2]

for _p in (
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[2] / "src")),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared_program.curriculum as C
from shared_program.scripts import eval_v2_4d_gate as G4
from run_perturbseq_virtual_phospho_20261129 import (
    aggregate_constructs_by_gene,
    build_gemgroup_design,
    calibrate_readout_matrix,
    compute_ksea_422_fast,
    parse_replogle_obs_id,
)

CMAP_DIR = WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap"
CACHE_DIR = CMAP_DIR / "_cache"
SCIPLEX_TAR = WS / "01_data/drug_perturbation/sciplex/GSE139944_RAW.tar"
TAHOE_DIR = WS / "01_data/drug_perturbation/tahoe"
REPLOGLE_H5AD = WS / "01_data/01_raw/perturb_seq/replogle_2022_figshare20029387/K562_gwps_raw_bulk_01.h5ad"
ATLAS_H5 = WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5"


C_AGG_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(int argc, char **argv) {
    if (argc < 6) return 1;
    const char *grp_path = argv[1];
    int n_cells = atoi(argv[2]);
    int n_genes = atoi(argv[3]);
    int n_groups = atoi(argv[4]);
    const char *out_path = argv[5];
    if (n_cells <= 0 || n_genes <= 0 || n_groups <= 0) return 1;

    int32_t *c2g = (int32_t *)malloc((size_t)n_cells * sizeof(int32_t));
    if (!c2g) return 2;
    FILE *fg = fopen(grp_path, "rb");
    if (!fg) { free(c2g); return 2; }
    if (fread(c2g, sizeof(int32_t), (size_t)n_cells, fg) != (size_t)n_cells) {
        fclose(fg);
        free(c2g);
        return 3;
    }
    fclose(fg);

    size_t mat_len = (size_t)n_groups * (size_t)n_genes;
    float *mat = (float *)calloc(mat_len, sizeof(float));
    if (!mat) { free(c2g); return 4; }

    char buf[256];
    long lines = 0, kept = 0;
    int skipped_header = 0;
    while (fgets(buf, sizeof(buf), stdin)) {
        char *p = buf;
        long g = 0, c = 0, u = 0;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '%') continue;
        if (*p < '0' || *p > '9') continue;
        if (!skipped_header) {
            /* Skip MatrixMarket dimensions header line: n_rows n_cols n_nnz */
            skipped_header = 1;
            continue;
        }
        while (*p >= '0' && *p <= '9') { g = g * 10 + (*p - '0'); p++; }
        while (*p == ' ' || *p == '\t') p++;
        while (*p >= '0' && *p <= '9') { c = c * 10 + (*p - '0'); p++; }
        while (*p == ' ' || *p == '\t') p++;
        while (*p >= '0' && *p <= '9') { u = u * 10 + (*p - '0'); p++; }
        lines++;
        if (c >= 1 && c <= n_cells && g >= 1 && g <= n_genes) {
            int32_t grp = c2g[c - 1];
            if (grp >= 0 && grp < n_groups) {
                mat[(size_t)grp * (size_t)n_genes + (size_t)(g - 1)] += (float)u;
                kept++;
            }
        }
    }

    FILE *fo = fopen(out_path, "wb");
    if (!fo) return 5;
    if (fwrite(mat, sizeof(float), mat_len, fo) != mat_len) return 6;
    fclose(fo);
    fprintf(stderr, "[C_AGG] lines=%ld kept=%ld n_groups=%d n_genes=%d\n", lines, kept, n_groups, n_genes);
    free(mat);
    free(c2g);
    return 0;
}
"""


# Explicit pharmacological HGNC target dictionary for Selleckchem compounds in sci-Plex3
# not matched by string normalization in Broad Repurposing Hub / Tahoe drug_metadata.
MANUAL_SCIPLEX_TARGETS: Dict[str, Tuple[str, str]] = {
    "S7570": ("KMT5A", "UNC0379 selective SETD8/KMT5A inhibitor"),
    "S8481": ("SIRT1", "SRT3025 selective SIRT1 activator/modulator"),
    "S7144": ("JAK2", "BMS-911543 selective JAK2 inhibitor"),
    "S1393": ("TOP2A;TOP2B", "Pirarubicin topoisomerase II inhibitor"),
    "S1155": ("STAT3", "S3I-201 STAT3 SH2 domain inhibitor"),
    "S1209": ("TYMS", "Fluorouracil (5-FU) thymidylate synthase inhibitor"),
    "S7582": ("KAT2A;KAT2B;KAT5;EP300", "Anacardic acid histone acetyltransferase inhibitor"),
    "S2018": ("AURKA;FLT3;KDR", "ENMD-2076 Aurora A / angiogenic kinase inhibitor"),
    "S2686": ("JAK2", "NVP-BSK805 selective JAK2 inhibitor"),
    "S7574": ("KDM1A", "GSK-LSD1 irreversible LSD1/KDM1A inhibitor"),
    "S8206": ("IDH1", "Ivosidenib (AG-120) mutant IDH1 inhibitor"),
    "S7239": ("TNKS;TNKS2", "G007-LK selective tankyrase 1/2 inhibitor"),
    "S2660": ("PSEN1;PSEN2;NCSTN;APH1A", "MK-0752 gamma-secretase inhibitor"),
    "S1012": ("IGF1R;INSR", "BMS-536924 dual IGF1R/IR kinase inhibitor"),
    "S1032": ("KDR;FLT1;FLT4;PDGFRA;KIT", "Motesanib (AMG-706) VEGFR/PDGFR/KIT inhibitor"),
    "S1168": ("HDAC1;HDAC2;HDAC3;HDAC8", "Sodium valproate class I HDAC inhibitor"),
    "S1319": ("TERT;TXNRD1", "Costunolide telomerase / thioredoxin reductase inhibitor"),
    "S1802": ("PRKAA1;PRKAA2", "AICAR AMPK ligand"),
    "S4125": ("HDAC1;HDAC2;HDAC3", "Sodium phenylbutyrate class I/IIa HDAC inhibitor"),
    "S8323": ("HDAC6", "ITSA-1 trichostatin-suppressor / HDAC6 modulator"),
    "S1703": ("HDAC1;HDAC2;HDAC3", "Divalproex sodium class I HDAC inhibitor"),
    "S2198": ("PIM1;PIM2;PIM3", "SGI-1776 pan-PIM kinase inhibitor"),
    "S7259": ("JAK2;STAT3", "FLLL32 dual JAK2/STAT3 inhibitor"),
    "S7581": ("KDM6B;KDM6A", "GSK-J1 JMJD3/UTX histone demethylase inhibitor"),
    "S2679": ("CDK9;CDK1;CDK2;CDK4;CDK6;CDK7", "Flavopiridol (Alvocidib) pan-CDK / CDK9 inhibitor"),
    "S1689": ("NR3C1", "Meprednisone glucocorticoid receptor agonist"),
    "S2779": ("HDAC1;HDAC3;HDAC6", "M344 HDAC1/3/6 inhibitor"),
    "S2804": ("SIRT1;SIRT2", "Sirtinol SIRT1/SIRT2 inhibitor"),
    "S1624": ("FDPS", "Alendronate farnesyl diphosphate synthase inhibitor"),
    "S2902": ("JAK1;JAK2", "S-Ruxolitinib (INCB018424) JAK1/JAK2 inhibitor"),
    "S1066": ("MAP2K1;MAP2K2", "SL-327 MEK1/2 inhibitor"),
    "S8496": ("EED;EZH2", "EED226 PRC2/EED allosteric inhibitor"),
    "S1973": ("POLA1;DCK", "Cyclocytidine (Ancitabine) cytarabine prodrug DNA polymerase alpha inhibitor"),
    "S1297": ("TUBB;TUBB4B", "Epothilone A beta-tubulin stabilizer"),
    "S1484": ("HDAC4;HDAC5;HDAC6;HDAC7", "MC1568 class IIa HDAC inhibitor"),
    "S8502": ("HDAC4;HDAC5;HDAC7;HDAC9", "TMP195 selective class IIa HDAC inhibitor"),
    "S2554": ("EGFR;PRKACA;PRKCA", "Daphnetin EGFR/PKA/PKC kinase inhibitor"),
    # Direct DNA crosslinkers / alkylators / non-human targets (explicitly flagged as no human protein target)
    "S1692": ("", "Busulfan direct DNA alkylating / crosslinking agent (no specific human protein target)"),
    "S1840": ("", "Lomustine nitrosourea DNA alkylating agent (no specific human protein target)"),
    "S1775": ("", "Thiotepa aziridine DNA crosslinking agent (no specific human protein target)"),
    "S1278": ("", "Altretamine DNA alkylating agent (no specific human protein target)"),
    "S1735": ("", "Mesna thiol uroprotective chemical detoxifier (no human protein target)"),
    "S3001": ("", "Clevudine HBV viral L-nucleoside polymerase inhibitor (viral target)"),
    "S1463": ("", "Ofloxacin bacterial DNA gyrase antibiotic (bacterial target)"),
}


def norm_drug_key(s: object) -> str:
    if pd.isna(s):
        return ""
    txt = str(s).lower().strip()
    txt = re.sub(r"\(.*?\)", " ", txt)
    for salt in (
        " dihydrochloride", " hydrochloride", " 2hcl", " hcl", " mesylate", " diphosphate",
        " phosphate", " citrate", " maleate", " sulfate", " sodium salt", " sodium",
        " trihydrate", " hydrate", " tosylate", " tartrate", " acetate", " free base",
    ):
        txt = txt.replace(salt, " ")
    return re.sub(r"[^a-z0-9]", "", txt)


def map_matrix_to_fit_z_fast(
    proj: G4.ExternalPriorProjector,
    counts: np.ndarray,
    gene_symbols: List[str],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact same arithmetic as V2Runner.map_rna_to_fit_z(input_kind='raw_counts', within_cohort_center=False),
    optimized to index only matched gene columns without copying 60k unmatched columns."""
    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(gene_symbols):
        s_up = str(sym).strip().upper()
        mapped_sym = proj.aliases.get(s_up, s_up)
        j = proj.gene_lookup.get(mapped_sym)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    n_rows = counts.shape[0]
    n_vocab = len(proj.vocab)
    rna_z = np.empty((n_rows, n_vocab), dtype=np.float32)

    single_v, single_c = [], []
    multi_pairs = []
    for j, ii in sorted(gene_cols.items()):
        if len(ii) == 1:
            single_v.append(j)
            single_c.append(ii[0])
        else:
            multi_pairs.append((j, ii))
    single_v_arr = np.asarray(single_v, dtype=np.int64)
    single_c_arr = np.asarray(single_c, dtype=np.int64)

    chunk = 4096
    sum_mean = 0.0
    sum_sq = 0.0
    gt6_cnt = 0
    for r0 in range(0, n_rows, chunk):
        r1 = min(r0 + chunk, n_rows)
        blk = np.asarray(counts[r0:r1], dtype=np.float32)
        mapped = np.full((r1 - r0, n_vocab), np.nan, dtype=np.float32)
        mapped[:, single_v_arr] = np.maximum(blk[:, single_c_arr], 0.0)
        for j, ii in multi_pairs:
            mapped[:, j] = np.mean(np.maximum(blk[:, ii], 0.0), axis=1)

        # Exact row_sum over mapped vocab genes (matches V2Runner.map_rna_to_fit_z!)
        row_sum = np.maximum(np.nansum(mapped, axis=1, keepdims=True), 1.0)
        ok = np.isfinite(mapped)
        x_log = np.log2(np.where(ok, mapped, 0.0) / row_sum * 1e6 + 1.0).astype(np.float32)
        rna_q = np.full_like(mapped, np.nan)
        rna_q[ok] = np.interp(x_log[ok], proj.src_knots, proj.dst_knots).astype(np.float32)
        rz = proj.quantile_to_fit_z(rna_q, within_cohort_center=False).astype(np.float32)
        rna_z[r0:r1] = rz
        sum_mean += float(np.sum(rz))
        sum_sq += float(np.sum(rz.astype(np.float64) ** 2))
        gt6_cnt += int(np.sum(np.abs(rz) > 6.0))

    tot_el = float(n_rows * n_vocab)
    mu = sum_mean / tot_el
    sd = float(np.sqrt(max(sum_sq / tot_el - mu * mu, 0.0)))
    audit = {
        "n_rows": int(n_rows),
        "genes_matched": int(len(gene_cols)),
        "gene_hit_rate": round(len(gene_cols) / float(n_vocab), 4),
        "fit_z_mean": round(mu, 4),
        "fit_z_std": round(sd, 4),
        "fit_z_gt6sd_rate": round(gt6_cnt / tot_el, 6),
    }
    return rna_z, audit


def main() -> int:
    t0 = time.time()
    CMAP_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading curriculum dataset & ExternalPriorProjector...", flush=True)
    ds = C.load_curriculum_dataset(
        WS,
        C.CurriculumConfig(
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
    proj = G4.ExternalPriorProjector(WS, ds)
    fref = dict(np.load(
        _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/F_REFERENCE.npz"),
        allow_pickle=False,
    ))

    # =========================================================================
    # STEP 2: Extract sci-Plex3 K562 Pseudobulks & Curate 188-Drug HGNC Targets
    # =========================================================================
    print("[2/4] Extracting sci-Plex3 K562 singlets & compiling C UMI aggregator...", flush=True)
    tf = tarfile.open(SCIPLEX_TAR, "r")
    df_ga = pd.read_csv(gzip.GzipFile(fileobj=tf.extractfile("GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz")), sep=" ")
    df_ht = pd.read_csv(gzip.GzipFile(fileobj=tf.extractfile("GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz")), sep="\t")
    cols_pd = [
        "cell", "n.umi", "qval_W", "top_to_second_best_ratio_W", "qval_P", "top_to_second_best_ratio_P",
        "cell_type", "replicate", "plate_oligo", "vehicle", "dose", "treatment",
        "catalog_number", "pathway_level_1", "pathway_level_2", "product_name", "target", "pathway",
    ]
    df_pd = pd.read_csv(gzip.GzipFile(fileobj=tf.extractfile("GSM4150378_sciPlex3_pData.txt.gz")), sep=" ", quotechar='"', usecols=cols_pd)
    tf.close()

    n_cells_all = len(df_pd)
    n_genes_sciplex = len(df_ga)
    gene_syms_sciplex = [str(x).strip() for x in df_ga["gene_short_name"]]

    is_k562_hq = (
        (df_pd["cell_type"] == "K562")
        & (df_pd["qval_W"] < 0.05)
        & (df_pd["qval_P"] < 0.05)
        & (df_pd["top_to_second_best_ratio_W"] >= 2.0)
        & (df_pd["top_to_second_best_ratio_P"] >= 2.0)
    ).to_numpy()

    # Group K562 cells by (is_vehicle, treatment, dose, replicate, plate_oligo) -> ~1,520 plate-resolved pseudobulks
    k_sub = df_pd.loc[is_k562_hq, ["vehicle", "treatment", "dose", "replicate", "plate_oligo", "product_name", "target", "pathway_level_1", "pathway_level_2", "pathway"]].copy()
    k_sub["orig_cell_idx"] = np.flatnonzero(is_k562_hq)
    k_sub["grp_key"] = np.where(
        k_sub["vehicle"],
        "VEH__" + k_sub["replicate"].astype(str) + "__" + k_sub["plate_oligo"].astype(str),
        k_sub["treatment"].astype(str) + "__" + k_sub["dose"].astype(int).astype(str) + "__" + k_sub["replicate"].astype(str) + "__" + k_sub["plate_oligo"].astype(str),
    )
    uniq_keys = sorted(k_sub["grp_key"].unique().tolist())
    key_to_gid = {k: i for i, k in enumerate(uniq_keys)}

    c2g = np.full(n_cells_all, -1, dtype=np.int32)
    c2g[k_sub["orig_cell_idx"].to_numpy()] = k_sub["grp_key"].map(key_to_gid).to_numpy(dtype=np.int32)

    grp_meta_rows = []
    for gk, gdf in k_sub.groupby("grp_key", sort=True):
        r0 = gdf.iloc[0]
        grp_meta_rows.append({
            "grp_idx": key_to_gid[gk],
            "grp_key": gk,
            "vehicle": bool(r0["vehicle"]),
            "treatment": str(r0["treatment"]),
            "dose_nM": float(r0["dose"]),
            "replicate": str(r0["replicate"]),
            "plate_oligo": str(r0["plate_oligo"]),
            "product_name": "" if bool(r0["vehicle"]) else str(r0["product_name"]).strip(),
            "sciplex_target_class": "" if bool(r0["vehicle"]) else str(r0["target"]).strip(),
            "pathway": "" if bool(r0["vehicle"]) else str(r0["pathway"]).strip(),
            "n_cells": int(len(gdf)),
        })
    df_sciplex_rows = pd.DataFrame(grp_meta_rows).sort_values("grp_idx").reset_index(drop=True)

    t_agg = time.time()
    tmp_parent = os.environ.get("SCP2000_TMPDIR") or None
    decompress_bin = shutil.which("pigz") or "gzip"
    with tempfile.TemporaryDirectory(prefix="sciplex_k562_agg_", dir=tmp_parent) as tmp_dir_s:
        tmp_dir = Path(tmp_dir_s)
        c_src_p = tmp_dir / "sciplex_k562_agg.c"
        c_bin_p = tmp_dir / "sciplex_k562_agg"
        grp_bin_p = tmp_dir / "sciplex_c2g.bin"
        out_bin_p = tmp_dir / "sciplex_k562_counts.bin"
        c_src_p.write_text(C_AGG_SRC, encoding="utf-8")
        c2g.tofile(grp_bin_p)
        subprocess.check_call(["gcc", "-O3", str(c_src_p), "-o", str(c_bin_p)])

        tar_cmd = [
            "tar", "-xOf", str(SCIPLEX_TAR),
            "GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz",
        ]
        gz_cmd = [decompress_bin, "-dc"]
        agg_cmd = [
            str(c_bin_p), str(grp_bin_p),
            str(n_cells_all), str(n_genes_sciplex), str(len(uniq_keys)),
            str(out_bin_p),
        ]
        p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
        assert p_tar.stdout is not None
        p_gz = subprocess.Popen(gz_cmd, stdin=p_tar.stdout, stdout=subprocess.PIPE)
        p_tar.stdout.close()
        assert p_gz.stdout is not None
        p_agg = subprocess.Popen(agg_cmd, stdin=p_gz.stdout)
        p_gz.stdout.close()
        rc_agg = p_agg.wait()
        rc_gz = p_gz.wait()
        rc_tar = p_tar.wait()
        if rc_tar != 0:
            raise subprocess.CalledProcessError(rc_tar, tar_cmd)
        if rc_gz != 0:
            raise subprocess.CalledProcessError(rc_gz, gz_cmd)
        if rc_agg != 0:
            raise subprocess.CalledProcessError(rc_agg, agg_cmd)
        sciplex_counts = np.fromfile(out_bin_p, dtype=np.float32).reshape(len(uniq_keys), n_genes_sciplex)
    print(f"  Aggregated {len(uniq_keys)} K562 plate-pseudobulks from {int(is_k562_hq.sum())} singlets in {time.time()-t_agg:.1f}s", flush=True)

    df_sciplex_rows["total_umi"] = sciplex_counts.sum(axis=1)

    # Build both pooled (treatment, dose) counts (752 rows + 16 plate DMSO) and 1,520 plate-resolved rows:
    #  1) Run V2Runner on all 1,520 plate-resolved pseudobulks (subtracting exact plate_oligo DMSO).
    #  2) Run V2Runner on the 752 pooled (drug, dose) + 2 replicate DMSO pseudobulks.
    # Include both sets in a single 2,290-row GPU batch.
    sciplex_rz_plate, sciplex_audit = map_matrix_to_fit_z_fast(proj, sciplex_counts, gene_syms_sciplex)
    print("  sci-Plex3 rna_fit_z sensor audit:", json.dumps(sciplex_audit), flush=True)

    # Curate 188-compound HGNC target table
    with h5py.File(ATLAS_H5, "r") as hf:
        gwps_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["K562_GWPS_9866Genes/knockdown_genes"][:]]
    gwps_set = set(gwps_genes)

    rep1 = pd.read_csv(WS / "01_data/01_raw/atlas/public_transcriptomics_20260915/prism_repurposing_20260917/primary-screen-replicate-collapsed-treatment-info.csv")
    rep2 = pd.read_csv(WS / "01_data/01_raw/atlas/public_transcriptomics_20260915/prism_repurposing_20260917/secondary-screen-replicate-collapsed-treatment-info.csv")
    tahoe_dm = pd.read_parquet(TAHOE_DIR / "metadata/drug_metadata.parquet")

    name_to_targets: Dict[str, Set[str]] = {}
    for df_r, ncol, tcol in [(rep1, "name", "target"), (rep2, "name", "target"), (tahoe_dm, "drug", "targets")]:
        for _, r in df_r.iterrows():
            t = str(r.get(tcol, "")).strip()
            if not t or t in ("nan", "None"):
                continue
            genes = {proj.aliases.get(g.strip().upper(), g.strip().upper()) for g in re.split(r"[,;|\s]+", t) if g.strip() and g.strip() not in ("nan", "None")}
            raw_nm = str(r.get(ncol, ""))
            for part in [raw_nm] + re.split(r"[(),/]", raw_nm):
                nk = norm_drug_key(part)
                if len(nk) >= 4:
                    name_to_targets.setdefault(nk, set()).update(genes)

    k_ht_meta = df_ht[(df_ht["cell_type"] == "K562") & (~df_ht["vehicle"])][["treatment", "catalog_number", "CAS.Number", "name", "SMILES"]].drop_duplicates("treatment")
    k_pd_meta = df_sciplex_rows[~df_sciplex_rows["vehicle"]][["treatment", "product_name", "sciplex_target_class", "pathway"]].drop_duplicates("treatment")
    drugs_df = k_pd_meta.merge(k_ht_meta, on="treatment", how="left").sort_values("treatment").reset_index(drop=True)

    curated_rows = []
    for _, r in drugs_df.iterrows():
        trt = str(r["treatment"])
        t_set: Set[str] = set()
        src_note = ""
        if trt in MANUAL_SCIPLEX_TARGETS:
            man_genes, man_note = MANUAL_SCIPLEX_TARGETS[trt]
            if man_genes:
                t_set = {proj.aliases.get(g.strip().upper(), g.strip().upper()) for g in man_genes.split(";") if g.strip()}
            src_note = f"Curated_Selleckchem ({man_note})"
        else:
            for raw in (r["product_name"], r["name"]):
                if pd.isna(raw):
                    continue
                for part in [str(raw)] + re.split(r"[(),/?]", str(raw)):
                    nk = norm_drug_key(part)
                    if nk in name_to_targets:
                        t_set |= name_to_targets[nk]
            if t_set:
                src_note = "DrugRepurposingHub_Tahoe"

        in_gwps = sorted(t_set & gwps_set)
        curated_rows.append({
            "treatment": trt,
            "product_name": str(r["product_name"]).strip(),
            "cas_number": str(r["CAS.Number"]) if pd.notna(r["CAS.Number"]) else "",
            "sciplex_target_class": str(r["sciplex_target_class"]),
            "pathway": str(r["pathway"]),
            "targets_hgnc_all": ";".join(sorted(t_set)),
            "targets_in_k562_gwps": ";".join(in_gwps),
            "n_targets_all": len(t_set),
            "n_targets_in_k562_gwps": len(in_gwps),
            "target_source": src_note if src_note else "Unmapped_NonSpecific",
        })
    df_drugs_curated = pd.DataFrame(curated_rows)
    df_drugs_curated.to_csv(CMAP_DIR / "SCIPLEX3_188_COMPOUNDS_TARGET_ANNOTATION.tsv", sep="\t", index=False)
    print(
        f"  sci-Plex3 188 drugs target curation: {(df_drugs_curated['n_targets_all']>0).sum()}/188 with human protein targets, "
        f"{(df_drugs_curated['n_targets_in_k562_gwps']>0).sum()}/188 with >=1 target in K562_GWPS (9,866 knockdowns)!",
        flush=True,
    )
    unm_left = df_drugs_curated[df_drugs_curated["target_source"] == "Unmapped_NonSpecific"]
    if len(unm_left) > 0:
        print("  Remaining unmapped compounds:", unm_left[["treatment", "product_name", "sciplex_target_class"]].to_dict("records"), flush=True)

    np.savez(
        CACHE_DIR / "sciplex3_k562_prepared.npz",
        rna_z=sciplex_rz_plate,
        rows_json=df_sciplex_rows.to_json(orient="records"),
        audit_json=json.dumps(sciplex_audit),
    )
    del sciplex_counts, sciplex_rz_plate

    # =========================================================================
    # STEP 3: Build Replogle K562 GWPS Full-Transcriptome RNA-CMap & F0-CMap Reference (9,866 Knockdowns)
    # =========================================================================
    print("[3/4] Building Replogle K562 GWPS (9,866 knockdowns) full-transcriptome RNA-CMap & F0-CMap reference...", flush=True)
    adata = ad.read_h5ad(REPLOGLE_H5AD)
    X_rep = np.maximum(np.asarray(adata.X, dtype=np.float32), 0.0)
    obs_rep = adata.obs.copy()
    obs_ids = [str(x) for x in obs_rep.index]
    rep_genes = [str(x).strip().upper() for x in adata.var["gene_name"]]
    parsed = [parse_replogle_obs_id(oid) for oid in obs_ids]
    target_genes = np.array([p[0] for p in parsed], dtype=object)
    is_nt_any = np.array([p[1] for p in parsed], dtype=bool)
    core_nt = obs_rep["core_control"].to_numpy(dtype=bool) & np.isfinite(obs_rep["num_cells_filtered"].to_numpy(dtype=np.float64))
    ncells = obs_rep["num_cells_filtered"].to_numpy(dtype=np.float64)
    cnv_z = obs_rep["cnv_score_z"].to_numpy(dtype=np.float64)

    rep_rz, _ = map_matrix_to_fit_z_fast(proj, X_rep, rep_genes)
    del X_rep

    # Identify which of the 19,938 vocab columns are directly measured in Replogle K562 GWPS (~7,816 genes)
    measured_vocab_cols = sorted({
        proj.gene_lookup[proj.aliases.get(g, g)]
        for g in rep_genes
        if proj.aliases.get(g, g) in proj.gene_lookup
    })
    measured_vocab_idx = np.asarray(measured_vocab_cols, dtype=np.int64)
    rep_rz_meas = rep_rz[:, measured_vocab_idx]

    X_batch, _ = build_gemgroup_design(obs_rep, core_nt)
    kd_rows = np.flatnonzero(~is_nt_any)

    # Calibrate full measured transcriptome RNA (11,258 x 7,816) -> aggregate to 9,866 knockdowns!
    d_rna_m, _, s_rna_m, _ = calibrate_readout_matrix(rep_rz_meas, core_nt, ncells, X_batch, cnv_z)
    kd_genes_order, g_d_rna_meas, g_z_rna_meas = aggregate_constructs_by_gene(kd_rows, target_genes, d_rna_m, s_rna_m)
    del d_rna_m, s_rna_m, rep_rz_meas

    # Also compute exact F0 (33,101 sites) -> kinase_catalog KSEA_F0 for all 9,866 knockdowns!
    raw_dp_rep, _, _ = C._predict_rna_proteins(WS, rep_rz, proj.rna_keys)
    f0_rep = (fref["F_mean"][None, :] + fref["F_beta"][None, :] * raw_dp_rep[:, fref["site_parent_index"]]).astype(np.float32)
    del raw_dp_rep

    emap_df = pd.read_csv((Path(__file__).resolve().parents[2] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    s3_mod = G4._load_mod("_s3_prep", G4.AGY_STEP3)
    maps3 = s3_mod.build_site_and_kinase_maps()
    sc_lookup = {str(k): i for i, k in enumerate(np.asarray(ds.scored_site_keys, dtype=str))}
    kin_to_sc: Dict[str, np.ndarray] = {}
    for kn, edges in maps3["kin_edges"].items():
        cols = [sc_lookup[maps3["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps3["site_keys"][int(c)] in sc_lookup]
        if len(cols) >= 5:
            kin_to_sc[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)
    kin_cols_422 = [kin_to_sc.get(en, kin_to_sc.get(hk)) for en, hk in zip(kdir_names, raw_hgnc_422)]

    ksea_f0_rep = compute_ksea_422_fast(f0_rep, kin_cols_422)
    del f0_rep
    d_kf0, _, s_kf0, _ = calibrate_readout_matrix(ksea_f0_rep, core_nt, ncells, X_batch, cnv_z)
    _, g_d_ksea_f0, g_z_ksea_f0 = aggregate_constructs_by_gene(kd_rows, target_genes, d_kf0, s_kf0)

    assert kd_genes_order == gwps_genes, "Knockdown gene order mismatch with ATLAS_H5!"
    np.savez(
        CACHE_DIR / "replogle_gwps_rnacmap_f0.npz",
        knockdown_genes=np.asarray(kd_genes_order, dtype="U32"),
        measured_vocab_idx=measured_vocab_idx,
        delta_rna_meas=g_d_rna_meas.astype(np.float16),
        z_cal_rna_meas=g_z_rna_meas.astype(np.float16),
        delta_KSEA_F0=g_d_ksea_f0.astype(np.float32),
        z_cal_KSEA_F0=g_z_ksea_f0.astype(np.float32),
    )
    del rep_rz, g_d_rna_meas, g_z_rna_meas
    print(f"  Saved Replogle 9,866-gene RNA-CMap ({len(measured_vocab_idx)} genes) & F0-KSEA reference.", flush=True)

    # =========================================================================
    # STEP 4: Map Tahoe-100M (67,018 rows across 50 cell lines) into 4 Cell-Line Shards
    # =========================================================================
    print("[4/4] Mapping Tahoe-100M (67,018 rows x 62,710 genes) into 4 cell-line GPU shards...", flush=True)
    t_th = time.time()
    tahoe_counts = np.load(TAHOE_DIR / "pseudobulk/counts.npy", mmap_mode="r")
    tahoe_rows = pd.read_csv(TAHOE_DIR / "pseudobulk/rows.tsv", sep="\t")
    tahoe_genes = pd.read_csv(TAHOE_DIR / "pseudobulk/genes.tsv", sep="\t")
    tahoe_sm = pd.read_parquet(TAHOE_DIR / "metadata/sample_metadata.parquet")
    tahoe_rows = tahoe_rows.merge(tahoe_sm[["sample", "plate", "drug", "drugname_drugconc"]], on="sample", how="left")

    tahoe_rz, tahoe_audit = map_matrix_to_fit_z_fast(proj, tahoe_counts, tahoe_genes["gene_symbol"].astype(str).tolist())
    print(f"  Mapped all 67,018 Tahoe rows in {time.time()-t_th:.1f}s | audit={json.dumps(tahoe_audit)}", flush=True)

    uniq_cl = sorted(tahoe_rows["cell_line_id"].unique().tolist())
    cl_to_idx = {c: i for i, c in enumerate(uniq_cl)}
    tahoe_rows["cl_idx"] = tahoe_rows["cell_line_id"].map(cl_to_idx)
    tahoe_rows["gid"] = 3100 + tahoe_rows["cl_idx"]

    n_shards = 4
    cl_chunks = np.array_split(np.arange(len(uniq_cl)), n_shards)
    for si, cl_arr in enumerate(cl_chunks):
        mask_s = tahoe_rows["cl_idx"].isin(set(cl_arr.tolist())).to_numpy()
        sub_df = tahoe_rows.loc[mask_s].reset_index(drop=True)
        sub_rz = tahoe_rz[mask_s]
        np.save(CACHE_DIR / f"tahoe_shard_{si}_rna_z.npy", sub_rz)
        sub_df.to_parquet(CACHE_DIR / f"tahoe_shard_{si}_meta.parquet", index=False)
        print(f"  Shard {si}: {len(sub_df)} rows across {len(cl_arr)} cell lines saved.", flush=True)

    (CACHE_DIR / "tahoe_prep_audit.json").write_text(json.dumps(tahoe_audit, indent=2) + "\n")
    print(f"[DONE] All preprocessing completed in {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
