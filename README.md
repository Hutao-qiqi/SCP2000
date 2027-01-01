<div align="center">

# SCP2000

**Resolving the phosphoproteome across scales from transcriptomes**

Shuye Liu<sup>1</sup>, Shentao Wang<sup>2</sup>, Zhihong Luo<sup>1,3,5</sup>, Lang Chen<sup>1,3,5</sup>, Guan Wang<sup>1,3,5,\*</sup>, Zheming Liu<sup>4,\*</sup>, and Ke Gong<sup>1,3,5,†,\*</sup>

<sup>1</sup> Taikang Medical School (School of Basic Medical Sciences), Wuhan University · <sup>2</sup> The First Clinical Medical School of Wuhan University · <sup>3</sup> Taikang Center for Life and Medical Sciences, Wuhan University · <sup>4</sup> Cancer Center, Renmin Hospital of Wuhan University · <sup>5</sup> Hubei Province Key Laboratory of Allergy and Immunology, Wuhan University · <sup>†</sup> Lead Contact

<p>
  <a href="https://doi.org/10.64898/2026.11.29.769864"><img src="https://img.shields.io/badge/bioRxiv-10.64898%2F2026.11.29.769864-B31B1B?style=flat-square" alt="bioRxiv"></a>
  <a href="https://scp2000.cloud"><img src="https://img.shields.io/badge/Web%20Portal-scp2000.cloud-0F4C81?style=flat-square" alt="Web Portal"></a>
  <a href="https://huggingface.co/HuTaoqiqi/SCP2000"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Weights"></a>
  <a href="https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data"><img src="https://img.shields.io/badge/Hugging%20Face-Source%20Data-F59E0B?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Source Data"></a>
  <a href="https://doi.org/10.5281/zenodo.25411519"><img src="https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25411519-1682D4?style=flat-square" alt="Zenodo"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2E7D32?style=flat-square" alt="License: Apache 2.0"></a>
</p>

</div>

SCP2000 is a dual-encoder deep learning framework that predicts site-specific protein phosphorylation—distinguishing dynamic site regulation from parent-protein abundance—and substrate-based kinase activity (`KSEA` / `INKA`) directly from transcriptomes, spanning bulk RNA-seq, single-cell pseudobulks, spatial transcriptomics, and H&E pathology slides. Candidate Ser/Thr/Tyr sites are represented from protein sequence and 3D structure rather than a fixed output layer, enabling inference across both the human reference catalog indexed at [scp2000.cloud](https://scp2000.cloud) and custom or exogenous protein sequences through the Python package.

## Model Overview

<p align="center">
  <img src="assets/scp2000_architecture.png" alt="SCP2000 architecture and pan-tissue signaling atlas overview" width="100%">
</p>

*Overview of SCP2000: training corpus and biological priors, dual-encoder site-level phosphorylation architecture decoupling dynamic site regulation from parent-protein abundance, and zero-retraining inference across bulk, single-cell, spatial, mouse, and H&E cohorts.*

### At a Glance

| Training Corpus | Human Phosphosite Catalog | Cross-Scale Modalities | Pan-Tissue Signaling Atlas |
| :---: | :---: | :---: | :---: |
| **141** MS studies | **133,113** catalog sites (**33,101** core) | **Bulk · scRNA · Spatial · H&E · Mouse** | **2,865** human & mouse cohorts |

## Interactive Web Portal

Browse the pan-tissue signaling atlas and project custom transcriptomes without local installation at **[scp2000.cloud](https://scp2000.cloud)**.

[![SCP2000 Web Portal](assets/scp2000_portal_preview.png)](https://scp2000.cloud)

## Installation

Requires Python 3.10+ on Linux or macOS. Inference runs on CPU or an NVIDIA GPU (tested on an NVIDIA RTX 3090 with CUDA 12.1).

```bash
git clone https://github.com/Hutao-qiqi/SCP2000.git
cd SCP2000

# Option 1: pip
pip install -e ".[hub,stats,plotting]"
# Optional H&E spatial flow dependencies (timm, torchdiffeq, zuko):
pip install -e ".[spatial]"

# Option 2: conda
conda env create -f environment.yml
conda activate scp2000
```

## Model Weights and Data

Download `scp2000_frozen_ensemble.pt` and `scp2000_inference_assets.npz` from [Hugging Face](https://huggingface.co/HuTaoqiqi/SCP2000) or [Zenodo](https://doi.org/10.5281/zenodo.25411519) and place them under `weights/` (or point `SCP2000_BUNDLE_PATH` and `SCP2000_ASSETS_PATH` to their paths).

| Resource | Location | Environment Variable / Notes |
| :--- | :--- | :--- |
| **Frozen ensemble weights & inference assets** | [HuTaoqiqi/SCP2000](https://huggingface.co/HuTaoqiqi/SCP2000) · [Zenodo](https://doi.org/10.5281/zenodo.25411519) | `SCP2000_BUNDLE_PATH`, `SCP2000_ASSETS_PATH` |
| **Manuscript source data** (`PANELS.tsv`, `Fig. 1–7`, `Fig. S1–S22`, `Tables S1–S6`) | [HuTaoqiqi/SCP2000-Source-Data](https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data) | `SCP2000_SOURCE_DATA_ROOT` |
| **Upstream primary cohorts** (CPTAC PDC, GDC/TCGA, I-SPY2, DecryptM, DepMap, GEO) | [`data/README.md`](data/README.md) · [`data/SOURCE_DATA_MANIFEST.tsv`](data/SOURCE_DATA_MANIFEST.tsv) | Public and dbGaP accessions |
| **Optional H&E-to-spatial flow weights** | [peng-lab/phoenix](https://huggingface.co/peng-lab/phoenix) | `SCP2000_PHOENIX_FLOW_PATH` |

## Usage

### Command-Line Interface

```bash
# 1. Predict site-specific phosphorylation and substrate-based kinase activity (KSEA) from RNA TPM (genes x samples)
scp2000 predict \
  --tpm cohort_tpm.tsv \
  --bundle weights/scp2000_frozen_ensemble.pt \
  --assets weights/scp2000_inference_assets.npz \
  --out-dir results/cohort_predictions

# 2. Map a gene x sample TPM matrix onto the frozen CPTAC FIT-z reference coordinate
scp2000 normalize \
  --tpm cohort_tpm.tsv \
  --reference-knots weights/scp2000_inference_assets.npz \
  --out results/normalized_fit_z.tsv

# 3. Run standalone substrate-based KSEA on any site x sample matrix (bundled PhosphoSitePlus edges by default, or pass --edges custom_edges.tsv)
scp2000 ksea \
  --sites results/cohort_predictions/predicted_sites_Y.tsv \
  --assets weights/scp2000_inference_assets.npz \
  --out results/ksea_scores.tsv

# 4. Inspect checkpoint bundle metadata and parameter loading
scp2000 inspect-bundle --bundle weights/scp2000_frozen_ensemble.pt
```

### Python API

```python
from scp2000 import predict_from_tpm, normalize_tpm_matrix, compute_ksea

out = predict_from_tpm(
    "cohort_tpm.tsv",
    bundle_path="weights/scp2000_frozen_ensemble.pt",
    assets_path="weights/scp2000_inference_assets.npz",
)
sites_df = out.sites         # [33,101 core sites x N samples]
d_dynamic_df = out.d_dynamic
ksea_df = out.ksea           # substrate-based kinase activity (KSEA)
```

<details>
<summary><strong>Input matrix format, normalization options, and full-catalog / custom-protein scoring</strong></summary>

- **Input matrix**: Provide a TSV or CSV (gzip-compressed supported) with gene symbols in the first column and one column per sample. Sample labels must be unique. The SDK first matches exact vocabulary symbols after trimming and case normalization, then applies aliases to remaining names; duplicate gene rows are averaged over finite entries, and samples with no finite matched expression raise an error. Inspect `genes_matched` and `finite_entry_rate` in the prediction audit when moving between annotation releases.
- **Alias resolution consistency**: Earlier builds applied aliases before checking exact vocabulary matches. If an input includes a reference gene whose current alias points elsewhere, regenerate its normalized matrix and predictions with the same SDK release.
- **Pre-normalized inputs**: To pass the output of `scp2000 normalize` into `scp2000 predict`, specify `--input-kind fit_z`. For a custom quantile curve without fitted means and standard deviations, use `scp2000 normalize --output-scale reference_quantile`. CSV and TSV outputs preserve `float32` precision on re-import.
- **Full-catalog & custom-protein scoring**: The default `predict_from_tpm` path scores the **33,101 core sites**. To score all **133,113** catalog sites from prepared features, call `model.forward_catalogue(...)` with the matching `ParentBucketPack` and site indices. For custom or exogenous residues, run [`featurize_arbitrary_protein.py`](analyses/_shared/denovo_variant/featurize_arbitrary_protein.py), wrap site features in `SiteFeatureBatch`, and call `forward_site_batch(model, batch, u_state=...)` to obtain a `DecoderReadout`.

</details>

## Reproducing Manuscript Analyses and Figures

Analysis pipelines (`analyses/fig1_atlas_benchmarks/` through `analyses/fig7_target_discordance/` and `analyses/supp_mechanisms_ablations/`) and publication figure scripts (`figures/Fig1`–`Fig7`, `figures/FigS1`–`FigS22`) are indexed in [`analyses/ANALYSIS_INDEX.tsv`](analyses/ANALYSIS_INDEX.tsv) and [`PANELS.tsv`](PANELS.tsv).

```bash
python figures/compose.py Fig1 Fig2 --source-data /path/to/SCP2000-Source-Data
```

Use the unpacked Source Data directory as the input. When rendering multiple figures with `--out-dir`, each figure receives its own subdirectory and input record. Figure S1 generates an editable `draw.io` diagram. For the extra spatial and clinical trial inputs used by Figures 4, 6, and 7, see [Data Inputs](data/README.md#figure-inputs).

## Citation

```bibtex
@article{liu2026scp2000,
  title        = {Resolving the phosphoproteome across scales from transcriptomes},
  author       = {Liu, Shuye and Wang, Shentao and Luo, Zhihong and Chen, Lang and Wang, Guan and Liu, Zheming and Gong, Ke},
  journal      = {bioRxiv},
  year         = {2026},
  elocation-id = {2026.11.29.769864},
  doi          = {10.64898/2026.11.29.769864},
  url          = {https://doi.org/10.64898/2026.11.29.769864}
}
```

## Contact

Shuye Liu (`liushuye@whu.edu.cn`) · Guan Wang (`guanwang@whu.edu.cn`) · Zheming Liu (`ZhemingLiu@whu.edu.cn`) · Ke Gong (`kegong@whu.edu.cn`, Lead Contact)

## License and Disclaimer

- **Source code**: Software Copyright (c) 2026 Shuye Liu (sole software copyright and intellectual property owner), licensed under [Apache-2.0](LICENSE) ([`10.5281/zenodo.25411523`](https://doi.org/10.5281/zenodo.25411523)).
- **Model weights and SCP2000 Atlas**: [CC BY-NC 4.0](LICENSE-DATA) for non-commercial academic research, with commercial text and data mining reserved (see [`NOTICE`](NOTICE)).
- **Disclaimer**: SCP2000 and its outputs are provided for research use only and are not intended, validated, or approved for clinical diagnosis or treatment decisions.
