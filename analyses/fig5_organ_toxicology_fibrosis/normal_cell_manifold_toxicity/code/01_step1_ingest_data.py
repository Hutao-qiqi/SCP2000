"""Download reference datasets and curate a canonical panel of FDA-approved kinase inhibitors with annotated drug classes and primary targets.

Fetches external pharmacology files into the local experiment cache with HTTP caching and records direct kinase target mappings to establish standardized inputs for normal-cell toxicity and clinical adverse-event benchmarking.
"""
import os, sys, json, gzip, zipfile, time, urllib.request, urllib.parse
import numpy as np
import pandas as pd
import h5py

OUT_DIR = os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "experiments/bulk/kinase_toxicity_celltype_20261130")
DATA_DIR = os.path.join(OUT_DIR, "data")
UA = "SCP2000-Research-Repro/2.0 (+https://scp2000.cloud)"

def download_if_needed(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 100:
        print(f"[cached] {dest} ({os.path.getsize(dest)} bytes)")
        return
    print(f"[downloading] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    print(f"[done] {dest} ({os.path.getsize(dest)} bytes)")

# Curate Comprehensive Canonical Panel of 84 FDA-Approved Kinase Inhibitors (Roskoski / FDA / ChEMBL Phase 4)
# Format: (drug_name, drug_class, primary_kinase_targets_list)
FDA_KINASE_INHIBITORS = [
    # VEGFR / Angiokinase inhibitors
    ("Axitinib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4", "PDGFRB", "KIT"]),
    ("Sunitinib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4", "PDGFRB", "PDGFRA", "KIT", "FLT3", "RET"]),
    ("Sorafenib", "VEGFR_TKI", ["KDR", "FLT4", "BRAF", "RAF1", "PDGFRB", "KIT", "FLT3", "RET"]),
    ("Pazopanib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB", "KIT"]),
    ("Cabozantinib", "VEGFR_TKI", ["KDR", "MET", "RET", "AXL", "KIT", "FLT3"]),
    ("Lenvatinib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "PDGFRA", "KIT", "RET"]),
    ("Vandetanib", "VEGFR_TKI", ["KDR", "EGFR", "RET"]),
    ("Regorafenib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4", "TIE1", "TEK", "PDGFRB", "KIT", "RET", "RAF1", "BRAF"]),
    ("Tivozanib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4"]),
    ("Fruquintinib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4"]),
    ("Nintedanib", "VEGFR_TKI", ["KDR", "FLT1", "FLT4", "FGFR1", "FGFR2", "FGFR3", "PDGFRA", "PDGFRB", "SRC", "LCK"]),
    ("Ponatinib", "BCR_ABL_VEGFR_TKI", ["ABL1", "KDR", "FGFR1", "PDGFRA", "FLT3", "KIT", "RET", "SRC"]),
    # EGFR / HER2 / Pan-ERBB inhibitors
    ("Erlotinib", "EGFR_HER_TKI", ["EGFR"]),
    ("Gefitinib", "EGFR_HER_TKI", ["EGFR"]),
    ("Afatinib", "EGFR_HER_TKI", ["EGFR", "ERBB2", "ERBB4"]),
    ("Osimertinib", "EGFR_HER_TKI", ["EGFR"]),
    ("Dacomitinib", "EGFR_HER_TKI", ["EGFR", "ERBB2", "ERBB4"]),
    ("Mobocertinib", "EGFR_HER_TKI", ["EGFR", "ERBB2"]),
    ("Lapatinib", "EGFR_HER_TKI", ["EGFR", "ERBB2"]),
    ("Neratinib", "EGFR_HER_TKI", ["ERBB2", "EGFR", "ERBB4"]),
    ("Tucatinib", "EGFR_HER_TKI", ["ERBB2"]),
    # BTK inhibitors
    ("Ibrutinib", "BTK_TKI", ["BTK", "TEC", "ITK", "BMX", "EGFR"]),
    ("Acalabrutinib", "BTK_TKI", ["BTK"]),
    ("Zanubrutinib", "BTK_TKI", ["BTK", "TEC"]),
    ("Pirtobrutinib", "BTK_TKI", ["BTK"]),
    # BCR-ABL / KIT / PDGFR / SRC inhibitors
    ("Imatinib", "ABL_KIT_PDGFR_TKI", ["ABL1", "KIT", "PDGFRA", "PDGFRB"]),
    ("Dasatinib", "ABL_KIT_PDGFR_TKI", ["ABL1", "SRC", "LCK", "YES1", "FYN", "KIT", "PDGFRB", "EPHA2"]),
    ("Nilotinib", "ABL_KIT_PDGFR_TKI", ["ABL1", "KIT", "PDGFRA", "PDGFRB"]),
    ("Bosutinib", "ABL_KIT_PDGFR_TKI", ["ABL1", "SRC", "LYN", "HCK"]),
    ("Asciminib", "ABL_KIT_PDGFR_TKI", ["ABL1"]),
    ("Avapritinib", "ABL_KIT_PDGFR_TKI", ["PDGFRA", "KIT"]),
    ("Ripretinib", "ABL_KIT_PDGFR_TKI", ["KIT", "PDGFRA"]),
    # ALK / ROS1 / MET / RET / NTRK inhibitors
    ("Crizotinib", "ALK_MET_RET_NTRK_TKI", ["ALK", "MET", "ROS1"]),
    ("Ceritinib", "ALK_MET_RET_NTRK_TKI", ["ALK", "IGF1R", "INSR", "ROS1"]),
    ("Alectinib", "ALK_MET_RET_NTRK_TKI", ["ALK", "RET"]),
    ("Brigatinib", "ALK_MET_RET_NTRK_TKI", ["ALK", "EGFR", "ROS1", "IGF1R"]),
    ("Lorlatinib", "ALK_MET_RET_NTRK_TKI", ["ALK", "ROS1"]),
    ("Entrectinib", "ALK_MET_RET_NTRK_TKI", ["NTRK1", "NTRK2", "NTRK3", "ROS1", "ALK"]),
    ("Larotrectinib", "ALK_MET_RET_NTRK_TKI", ["NTRK1", "NTRK2", "NTRK3"]),
    ("Repotrectinib", "ALK_MET_RET_NTRK_TKI", ["ROS1", "NTRK1", "NTRK2", "NTRK3", "ALK"]),
    ("Capmatinib", "ALK_MET_RET_NTRK_TKI", ["MET"]),
    ("Tepotinib", "ALK_MET_RET_NTRK_TKI", ["MET"]),
    ("Selpercatinib", "ALK_MET_RET_NTRK_TKI", ["RET", "KDR"]),
    ("Pralsetinib", "ALK_MET_RET_NTRK_TKI", ["RET", "JAK2"]),
    # BRAF / MEK inhibitors
    ("Vemurafenib", "MAPK_BRAF_MEK", ["BRAF", "RAF1"]),
    ("Dabrafenib", "MAPK_BRAF_MEK", ["BRAF", "RAF1"]),
    ("Encorafenib", "MAPK_BRAF_MEK", ["BRAF", "RAF1"]),
    ("Trametinib", "MAPK_BRAF_MEK", ["MAP2K1", "MAP2K2"]),
    ("Cobimetinib", "MAPK_BRAF_MEK", ["MAP2K1", "MAP2K2"]),
    ("Binimetinib", "MAPK_BRAF_MEK", ["MAP2K1", "MAP2K2"]),
    ("Selumetinib", "MAPK_BRAF_MEK", ["MAP2K1", "MAP2K2"]),
    # JAK / TYK2 / SYK / ROCK inhibitors
    ("Ruxolitinib", "JAK_SYK_ROCK", ["JAK1", "JAK2"]),
    ("Tofacitinib", "JAK_SYK_ROCK", ["JAK1", "JAK3", "JAK2"]),
    ("Baricitinib", "JAK_SYK_ROCK", ["JAK1", "JAK2"]),
    ("Upadacitinib", "JAK_SYK_ROCK", ["JAK1"]),
    ("Abrocitinib", "JAK_SYK_ROCK", ["JAK1"]),
    ("Fedratinib", "JAK_SYK_ROCK", ["JAK2", "FLT3", "RET"]),
    ("Pacritinib", "JAK_SYK_ROCK", ["JAK2", "FLT3", "IRAK1", "CSF1R"]),
    ("Momelotinib", "JAK_SYK_ROCK", ["JAK1", "JAK2", "ACVR1"]),
    ("Deucravacitinib", "JAK_SYK_ROCK", ["TYK2"]),
    ("Fostamatinib", "JAK_SYK_ROCK", ["SYK", "FLT3", "KIT", "KDR", "RET"]),
    ("Belumosudil", "JAK_SYK_ROCK", ["ROCK2"]),
    ("Netarsudil", "JAK_SYK_ROCK", ["ROCK1", "ROCK2"]),
    # CDK4/6 inhibitors
    ("Palbociclib", "CDK4_6", ["CDK4", "CDK6"]),
    ("Ribociclib", "CDK4_6", ["CDK4", "CDK6"]),
    ("Abemaciclib", "CDK4_6", ["CDK4", "CDK6", "CDK9"]),
    ("Trilaciclib", "CDK4_6", ["CDK4", "CDK6"]),
    # FLT3 / CSF1R inhibitors
    ("Midostaurin", "FLT3_CSF1R", ["FLT3", "KIT", "PRKCA", "PRKCB", "PDGFRA", "PDGFRB", "KDR"]),
    ("Gilteritinib", "FLT3_CSF1R", ["FLT3", "AXL", "ALK"]),
    ("Quizartinib", "FLT3_CSF1R", ["FLT3", "KIT", "PDGFRA", "PDGFRB"]),
    ("Pexidartinib", "FLT3_CSF1R", ["CSF1R", "KIT", "FLT3"]),
    # FGFR inhibitors
    ("Erdafitinib", "FGFR_TKI", ["FGFR1", "FGFR2", "FGFR3", "FGFR4", "PDGFRA", "PDGFRB"]),
    ("Pemigatinib", "FGFR_TKI", ["FGFR1", "FGFR2", "FGFR3"]),
    ("Infigratinib", "FGFR_TKI", ["FGFR1", "FGFR2", "FGFR3"]),
    ("Futibatinib", "FGFR_TKI", ["FGFR1", "FGFR2", "FGFR3", "FGFR4"]),
    # PI3K (non-protein lipid kinases) / AKT / mTOR kinase-pathway inhibitors
    # Strictly canonical direct targets only: Class I PI3K inhibitors target lipid kinases (PIK3CA/CD/CG),
    # NOT BTK and NOT directly AKT1/2/MTOR; downstream AKT1/2/MTOR sensitivity proxies are isolated below.
    ("Alpelisib", "PI3K_AKT_MTOR", ["PIK3CA"]),
    ("Idelalisib", "PI3K_AKT_MTOR", ["PIK3CD"]),
    ("Copanlisib", "PI3K_AKT_MTOR", ["PIK3CA", "PIK3CD"]),
    ("Duvelisib", "PI3K_AKT_MTOR", ["PIK3CD", "PIK3CG"]),
    ("Capivasertib", "PI3K_AKT_MTOR", ["AKT1", "AKT2", "AKT3"]),
    ("Everolimus", "PI3K_AKT_MTOR", ["MTOR", "RPS6KB1"]),
    ("Temsirolimus", "PI3K_AKT_MTOR", ["MTOR", "RPS6KB1"]),
    ("Sirolimus", "PI3K_AKT_MTOR", ["MTOR", "RPS6KB1"]),
]

# Non-protein lipid-kinase inhibitors: flag explicitly and isolate downstream AKT1/AKT2/MTOR
# signaling proxies into a dedicated `downstream_proxy_targets` sensitivity column (zero BTK mapping).
NON_PROTEIN_LIPID_KINASE_PROXIES = {
    "Alpelisib": ["AKT1", "AKT2", "MTOR"],
    "Idelalisib": ["AKT1", "AKT2", "MTOR"],
    "Copanlisib": ["AKT1", "AKT2", "MTOR"],
    "Duvelisib": ["AKT1", "AKT2", "MTOR"],
}


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Download SIDER 4.1 & HPA Normal Single-Cell Type files
    download_if_needed("http://sideeffects.embl.de/media/download/drug_names.tsv", os.path.join(DATA_DIR, "sider_drug_names.tsv"))
    download_if_needed("http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz", os.path.join(DATA_DIR, "sider_meddra_all_se.tsv.gz"))
    download_if_needed("http://sideeffects.embl.de/media/download/meddra_freq.tsv.gz", os.path.join(DATA_DIR, "sider_meddra_freq.tsv.gz"))
    download_if_needed("https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip", os.path.join(DATA_DIR, "hpa_rna_single_cell_type.tsv.zip"))

    # 2. Check our 422 kinase HGNC vocabulary & substrate prior
    sc_ref_dir = os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936")
    with h5py.File(os.path.join(sc_ref_dir, "P_pathway.h5"), "r") as f:
        kdir_names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["enzyme_names" if "enzyme_names" in f else "enzyme_422_names"][:]]
        hgnc_422 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["hgnc_symbols"][:]]
    print(f"Loaded {len(hgnc_422)} kinases from P_pathway.h5")

    prior_df = pd.read_csv(os.path.join(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"), "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"), sep="\t")
    print("Prior cols:", list(prior_df.columns), "rows:", len(prior_df))

    hgnc_set = set(hgnc_422)
    kdir_set = set(kdir_names)
    missing_t = set()
    drug_rows = []
    for drug, dclass, targets in FDA_KINASE_INHIBITORS:
        in_422 = [t for t in targets if t in hgnc_set or t in kdir_set]
        for t in targets:
            if t not in hgnc_set and t not in kdir_set:
                missing_t.add(t)
        is_lipid = drug in NON_PROTEIN_LIPID_KINASE_PROXIES
        proxy_targets = NON_PROTEIN_LIPID_KINASE_PROXIES.get(drug, [])
        proxy_in_422 = [t for t in proxy_targets if t in hgnc_set or t in kdir_set]
        drug_rows.append({
            "drug_name": drug,
            "drug_class": dclass,
            "is_non_protein_lipid_kinase": is_lipid,
            "target_kinase_class": "lipid_kinase_non_protein" if is_lipid else "protein_kinase",
            "all_targets": ",".join(targets),
            "targets_in_422": ",".join(in_422),
            "n_targets_in_422": len(in_422),
            "downstream_proxy_targets": ",".join(proxy_targets),
            "downstream_proxy_targets_in_422": ",".join(proxy_in_422),
            "n_downstream_proxy_in_422": len(proxy_in_422),
        })
    df_drugs = pd.DataFrame(drug_rows)
    print(f"Total FDA kinase inhibitors: {len(df_drugs)}, with >=1 target in 422: {(df_drugs['n_targets_in_422']>0).sum()}")
    print("Targets not directly in 422:", sorted(missing_t))
    # Check which kinases ARE in hgnc_422 matching ALK, KIT, FLT, TEK, PIK3, NTRK, ROS1
    for sub in ["ALK", "KIT", "FLT", "TEK", "TIE", "PIK", "NTRK", "ROS", "PDGF", "FGFR", "ERBB", "JAK", "TYK", "ROCK", "BRAF", "RAF", "MAP2K", "CDK", "MTOR", "BTK", "SYK", "CSF1R", "RET", "MET"]:
        matches = [g for g in hgnc_422 if sub in g]
        print(f"  422 matches [{sub}]: {matches}")

    df_drugs.to_csv(os.path.join(DATA_DIR, "fda_kinase_inhibitors_raw_check.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
