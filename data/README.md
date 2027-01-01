# Data Inputs

Raw expression matrices and clinical records are not stored in this repository. Download the public datasets listed in **Supplementary Table S1** (and indexed per module in [`data/SOURCE_DATA_MANIFEST.tsv`](SOURCE_DATA_MANIFEST.tsv)) from their original archives and configure the environment variables below before running reproduction scripts.

## Environment Variables

All reproduction scripts resolve paths through [`analyses/_shared/paths.py`](../analyses/_shared/paths.py), and the `scp2000` Python SDK/CLI resolves relative checkpoint paths through [`src/scp2000/bundle.py`](../src/scp2000/bundle.py):

| Environment Variable | Scope | Default / Fallback Order |
| :--- | :--- | :--- |
| `SCP2000_DATA_ROOT` | Optional unified base root for the `scp2000` SDK/CLI relative bundle/asset lookup and lowest-priority fallback for Tier-1/Tier-2 reproduction roots | Current directory (`.`) in `scp2000`; lowest-priority fallback in `analyses/_shared/paths.py` |
| `SCP2000_SOURCE_DATA_ROOT` | **Tier 1** public reproducibility directory (`PANELS.tsv`, `curated_panels/*.tsv`, `Source_Data_Figure_*.xlsx`, `Table_S1..S6.xlsx` from [`HuTaoqiqi/SCP2000-Source-Data`](https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data)) | `SCP2000_SOURCE_DATA_ROOT` -> `REPRO_DATA_DIR` -> `SCP2000_DATA_ROOT` -> `<repo_root>/data/source_data` |
| `SCP2000_RAW_COHORTS_ROOT` | **Tier 2** upstream public and controlled-access cohort directory (`cptac_pdc/`, `public_cohorts_2865/`, `clinical_trials/`, etc.) | `SCP2000_RAW_COHORTS_ROOT` -> legacy `SCP_ROOT` -> `REPRO_PKG_ROOT` -> `SCP2000_DATA_ROOT` -> `<repo_root>/data/raw_cohorts` |
| `SCP2000_INTERMEDIATES_ROOT` | **Tier 2** Stage-A decoded intermediates directory | `SCP2000_INTERMEDIATES_ROOT` -> `REPRO_PKG_ROOT` -> legacy `SCP_ROOT` -> `SCP2000_DATA_ROOT` -> `<repo_root>/data/intermediates` |
| `SCP2000_BUNDLE_PATH`, `SCP2000_ASSETS_PATH` | **Tier 1** frozen 3-seed ensemble checkpoint (`scp2000_frozen_ensemble.pt`) and companion static inference assets (`scp2000_inference_assets.npz`) | `<repo_root>/weights/` (or under `SCP2000_DATA_ROOT`) |

> **Legacy alias note:** Older upstream training and provenance scripts may read the legacy `SCP_ROOT` environment variable as an alias for `SCP2000_RAW_COHORTS_ROOT`. Setting `SCP2000_RAW_COHORTS_ROOT` takes precedence in `analyses/_shared/paths.py`; if invoking legacy Tier-2 provenance scripts directly, export `SCP_ROOT="$SCP2000_RAW_COHORTS_ROOT"` alongside it.

```bash
# Tier 1: public Source Data tables and frozen weights
export SCP2000_SOURCE_DATA_ROOT=/path/to/source_data
export SCP2000_BUNDLE_PATH=/path/to/weights/scp2000_frozen_ensemble.pt
export SCP2000_ASSETS_PATH=/path/to/weights/scp2000_inference_assets.npz

# Tier 2: upstream primary cohorts (plus legacy SCP_ROOT alias if needed)
export SCP2000_RAW_COHORTS_ROOT=/path/to/public_cohorts
export SCP_ROOT="$SCP2000_RAW_COHORTS_ROOT"
# Optional single fallback root for SDK/CLI relative paths:
# export SCP2000_DATA_ROOT=/path/to/scp2000_data
```

To render figures directly from the summary panel tables (`curated_panels/*.tsv` from [`HuTaoqiqi/SCP2000-Source-Data`](https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data)):

```bash
python figures/compose.py FigS2 --source-data "$SCP2000_SOURCE_DATA_ROOT" --skip-missing-images
```

## Figure inputs

Start with an unpacked Source Data release containing `PANELS.tsv`,
`curated_panels/`, `registered_panels/`, and `assets/`. The figure compositor
uses the resolved tables directly. The per-figure `prep.py` scripts instead
start from upstream study inputs and can require additional files.

```bash
python figures/compose.py Fig1 Fig2 Fig3 --source-data "$SCP2000_SOURCE_DATA_ROOT" --out-dir results/figures
```

- Figure 1A ships with a high-resolution rendering of the architecture.
- Figure 2D uses the cosine of the original loading vectors. The bundled
  summary in `figures/Fig2/pc1_alignment.json` is tied to the released contour
  by SHA-256. A new projection needs new loading statistics.
- Figures 4J and 6B can show the archived summary measurements without the
  corresponding tissue crops and biopsy tracks. The compositor reports when
  these layers are unavailable. For the full layout, set `SCP2000_FIGURE_AUX`
  to the directory containing the prepared `Fig4/data/`, `Fig5/data/`, and
  `Fig6/data/` directories. Use the same cohort release and column ordering.
  Figure 4 uses `J_Q1.png`, `J_Q4.png`, `J_geometry.json`, `K_risk.tsv`,
  `L_risk.tsv`, `KL_OS_contrasts.tsv`, and `L_statistics.json`. The Figure 5K
  replicate overlay uses `K_per_mouse_replicates.tsv`. Figure 6 reads
  `B_kinase_components.tsv`, `B_javelin_726_meta.tsv`, `Fig6A_pr74_art_only.png`
  and `I_cf6_22factors_screen.tsv`. The last two have alternatives in the
  public archive.
- Figure 7N needs the decoded endothelial coordinates. Figure 7R needs the
  registered Xenium cache and the matching OME-TIFF slide. These are separate
  from the summary tables. The compositor checks the frozen NPZ and metadata
  files against the registered digests before use.

```bash
export SCP2000_EC_UMAP=/path/to/li2022_sc_ec_6048_v2_decoded.npz
export SCP_XENIUM_DIR=/path/to/xenium_cache
export SCP_XENIUM_HE=/path/to/registered_slide.ome.tif
python figures/compose.py Fig7 --source-data "$SCP2000_SOURCE_DATA_ROOT" --dry-run
python figures/compose.py Fig7 --source-data "$SCP2000_SOURCE_DATA_ROOT"
```

Use `--skip-missing-images` only for a layout preview. It marks missing spatial
inputs with labeled placeholders. Source tables and their local paths are
recorded in the output directory in `USED_TABLES.json`.

## Public Data Sources by Module

| Modules | Primary Archives | Expected Subdirectories |
| :--- | :--- | :--- |
| `analyses/fig1_atlas_benchmarks/cptac_dream_benchmark`, `analyses/supp_mechanisms_ablations/architecture_ablation`, `analyses/fig7_target_discordance/calibration_rtk_census` | CPTAC PDC, ICGC proteogenomics, NCI-CPTAC DREAM (`syn8228304`), ProteomeXchange, GTEx v8, UniProt, AlphaFold DB | `cptac_pdc/`, `dream_proteogenomics/`, `gtex_v8/`, `reference/` |
| `analyses/fig2_perturbation_feedback/blind_target_virtual_dosing`, `analyses/fig2_perturbation_feedback/perturbseq_decryptm`, `analyses/fig2_perturbation_feedback/phospho_cmap_drug_signatures`, `analyses/fig2_perturbation_feedback/literature_claim_replication`, `analyses/fig1_atlas_benchmarks/causal_phospho_validation`, `analyses/supp_mechanisms_ablations/weight_mechanism_af3_switches` | Replogle Perturb-seq (`Figshare 20029387`), decryptM (`PXD037285`), Tahoe-100M, sci-Plex, GEO inhibitor series, DrugComb, GDSC2, CORUM, PhosphoSitePlus | `perturbseq_replogle/`, `decryptm_pxd037285/`, `tahoe_100m/`, `sciplex/`, `geo_perturbations/`, `drugcomb/`, `gdsc2/`, `literature_28papers/` |
| `analyses/fig3_driver_rewiring/somatic_driver_mutations`, `analyses/fig3_driver_rewiring/driver_cnv_biallelic` | CPTAC PDC somatic MAF/CNA, UCSC Xena TCGA, BeatAML (`PDC000478`), DepMap CRISPR | `cptac_pdc/`, `tcga_xena/`, `depmap_24q2/` |
| `analyses/fig4_spatial_histology/visium_ligand_receptor`, `analyses/fig4_spatial_histology/he_phoenix_spatial_signaling`, `analyses/fig1_atlas_benchmarks/signaling_programs_tcga`, `analyses/fig4_spatial_histology/tumor_stroma_attribution`, `analyses/fig4_spatial_histology/visium_geomx_coprofiling`, `analyses/fig4_spatial_histology/sc_spatial_ecotypes` | CELLxGENE, TISCH2, 10x Visium/Xenium, GeoMx DSP, GEO (`GSE288406`, `GSE327983`), NCI GDC TCGA slides, `peng-lab/phoenix`, SCP2000 Atlas shards | `sc_pancancer_297/`, `spatial_186/`, `gdc_tcga_wsi/`, `models/phoenix_hf/`, `atlas_v2_shards/` |
| `analyses/fig5_organ_toxicology_fibrosis/murine_cross_species_zeroshot`, `analyses/fig5_organ_toxicology_fibrosis/normal_cell_manifold_toxicity`, `analyses/fig5_organ_toxicology_fibrosis/multicox_ici_mouse_strains`, `analyses/fig5_organ_toxicology_fibrosis/drug_feedback_sc_toxicity` | Tabula Sapiens, Human Lung Cell Atlas, HPA, openFDA FAERS / SIDER, NIBR PDXE, ProteomeXchange (`PXD022728`, `PXD063122`), GEO | `normal_human_sc_atlas/`, `hpa_v23/`, `openfda_faers_spl/`, `mouse_proteomexchange/`, `mouse_geo_cohorts/`, `human_non_tumor_biopsies/` |
| `analyses/fig6_clinical_trials/rct_trial_replication`, `analyses/fig6_clinical_trials/ispy2_ccle_drug_allocation`, `analyses/fig6_clinical_trials/intra_genotype_rct_stratification`, `analyses/supp_mechanisms_ablations/foundation_model_panel_benchmarks` | Published trial tables (`JAVELIN Renal 101`, `CheckMate 025`, `IMmotion150`, `ICON7 GSE140082`, `I-SPY2 GSE194040`), DepMap/GDSC/CTRP | `clinical_trials/`, `depmap_ccle/` |
| `analyses/fig7_target_discordance/sjs_ten_jak_stat`, `analyses/fig7_target_discordance/breast_igf1r_estrogen`, `analyses/fig7_target_discordance/ccrcc_fgfr1_vegf_bypass` | `PXD044477`, SJS/TEN GEO cohorts, Tahoe-100M, I-SPY2/METABRIC/TCGA-BRCA, NCI PDMR / NIBR PDXE, `BIONIKK GSE166004`, `E-MTAB-3267`, 10x Xenium | `sjsten_cohorts/`, `tahoe_100m/`, `igf1r_pdxe_pdmr/`, `antivegf_18cohorts/` |
| `analyses/fig1_atlas_benchmarks/pan_tissue_atlas` | SCP2000 Pan-Tissue Atlas construction across 2,865 public bulk, single-cell, spatial, murine, and TCGA H&E cohorts ([scp2000.cloud](https://scp2000.cloud)) | `public_cohorts_2865/`, `weights/` |

All external datasets remain subject to the licenses and data use terms of their originating repositories.
