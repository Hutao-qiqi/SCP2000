# SCP2000

**Resolving the phosphoproteome across scales from transcriptomes**

Shuye Liu¹, Shentao Wang², Guan Wang¹,³,⁵,\*, Zheming Liu⁴,\*, and Ke Gong¹,³,⁵,†,\*  
¹ Taikang Medical School (School of Basic Medical Sciences), Wuhan University, Wuhan, China · ² The First Clinical Medical School of Wuhan University, Wuhan, China · ³ Taikang Center for Life and Medical Sciences, Wuhan University, Wuhan, China · ⁴ Cancer Center, Renmin Hospital of Wuhan University, Wuhan, China · ⁵ Hubei Province Key Laboratory of Allergy and Immunology, Taikang Medical School (School of Basic Medical Sciences), Wuhan University, Wuhan 430060, China · † Lead Contact

[Paper (bioRxiv)](https://doi.org/10.64898/2026.11.29.769864) · [Web Portal (scp2000.cloud)](https://scp2000.cloud) · [Model Weights (Hugging Face)](https://huggingface.co/HuTaoqiqi/SCP2000) · [Source Data (Hugging Face)](https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data) · [Zenodo](https://doi.org/10.5281/zenodo.25411519)

SCP2000 predicts site-specific protein phosphorylation (`Y_total = F + D`), 422 direct kinase/phosphatase activities (`K_direct` / `P_pathway`), and substrate-based kinase activity (`KSEA` / `INKA`) directly from transcriptomes (bulk RNA-seq, single-cell pseudobulks, spatial transcriptomics) and H&E pathology slides. Candidate Ser/Thr/Tyr sites are represented from protein sequence and 3D structure rather than a fixed output layer, enabling inference across both the human reference catalog indexed at [scp2000.cloud](https://scp2000.cloud) and custom or exogenous protein sequences through the Python package.

SCP2000 is also available as an interactive web portal at [scp2000.cloud](https://scp2000.cloud) for browsing the pan-tissue signaling atlas and projecting custom transcriptomes without local installation.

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

## Obtaining Model Weights and Data

Download `scp2000_frozen_ensemble.pt` and `scp2000_inference_assets.npz` from [Hugging Face](https://huggingface.co/HuTaoqiqi/SCP2000) or [Zenodo](https://doi.org/10.5281/zenodo.25411519) and place them under `weights/` (or point `SCP2000_BUNDLE_PATH` and `SCP2000_ASSETS_PATH` to their paths).

- **Model weights & inference assets**: [HuTaoqiqi/SCP2000](https://huggingface.co/HuTaoqiqi/SCP2000) / [Zenodo `10.5281/zenodo.25411519`](https://doi.org/10.5281/zenodo.25411519)
- **Manuscript source data** (`PANELS.tsv`, `Fig. 1–7`, `Fig. S1–S22`, `Tables S1–S6`): [HuTaoqiqi/SCP2000-Source-Data](https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data) (set `SCP2000_SOURCE_DATA_ROOT`)
- **Upstream primary cohorts** (CPTAC PDC, GDC/TCGA, I-SPY2, DecryptM, DepMap, GEO): public and dbGaP accessions are documented in [`data/README.md`](data/README.md) and [`data/SOURCE_DATA_MANIFEST.tsv`](data/SOURCE_DATA_MANIFEST.tsv)
- **Optional H&E-to-spatial flow weights**: fetched directly from [peng-lab/phoenix](https://huggingface.co/peng-lab/phoenix) (set `SCP2000_PHOENIX_FLOW_PATH`)

## Usage

### Input matrix

Use a TSV or CSV with gene symbols in the first column and one column per
sample. Gzip-compressed input is supported. Sample labels must be unique.
The SDK first matches exact vocabulary symbols after trimming and case
normalization, then applies aliases to other names. Duplicate gene rows are
averaged over their finite entries. Samples with no finite matched expression
raise an error. Check `genes_matched` and `finite_entry_rate` in the prediction
audit when moving between annotation releases.

Earlier builds applied aliases before checking exact vocabulary matches.
If an input includes a reference gene whose current alias points elsewhere,
regenerate its normalized matrix and predictions with the same SDK version.

### Command-line interface

```bash
# 1. Predict site phosphorylation (Y_total, F, D), 422 enzymes, and KSEA from RNA TPM (genes x samples)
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

# 3. Run standalone substrate-based KSEA on any site x sample matrix (uses bundled PhosphoSitePlus edges by default, or pass --edges custom_edges.tsv)
scp2000 ksea \
  --sites results/cohort_predictions/predicted_sites_Y.tsv \
  --assets weights/scp2000_inference_assets.npz \
  --out results/ksea_scores.tsv

# 4. Inspect checkpoint bundle metadata and parameter loading
scp2000 inspect-bundle --bundle weights/scp2000_frozen_ensemble.pt
```

To use the output of `normalize` as input to `predict`, pass
`--input-kind fit_z`. For a custom quantile curve without fitted means and
standard deviations, use `normalize --output-scale reference_quantile`.
CSV and TSV outputs preserve float32 values on re-import.

### Python API

```python
from scp2000 import predict_from_tpm, normalize_tpm_matrix, compute_ksea

out = predict_from_tpm(
    "cohort_tpm.tsv",
    bundle_path="weights/scp2000_frozen_ensemble.pt",
    assets_path="weights/scp2000_inference_assets.npz",
)
y_total_df = out.sites       # [33,101 sites x N samples]
d_dynamic_df = out.d_dynamic
enzymes_df = out.enzymes     # 422 kinases and phosphatases
ksea_df = out.ksea
```

The released `predict_from_tpm` path scores the **33,101 core sites**.
The reference catalog contains 133,113 sites. For full-catalog scoring from
prepared features, use `model.forward_catalogue(...)` with the matching
`ParentBucketPack` and site indices. For custom residues, use
[`featurize_arbitrary_protein.py`](analyses/_shared/denovo_variant/featurize_arbitrary_protein.py),
wrap the site features in `SiteFeatureBatch`, and call
`forward_site_batch(model, batch, u_state=...)` to obtain a `DecoderReadout`.

## Reproducing Manuscript Analyses and Figures

Analysis pipelines (`analyses/fig1_atlas_benchmarks/` through `analyses/fig7_target_discordance/` and `analyses/supp_mechanisms_ablations/`) and publication figure scripts (`figures/Fig1`–`Fig7`, `figures/FigS1`–`FigS22`) are indexed in [`analyses/ANALYSIS_INDEX.tsv`](analyses/ANALYSIS_INDEX.tsv) and [`PANELS.tsv`](PANELS.tsv).

```bash
python figures/compose.py Fig1 Fig2 --source-data /path/to/SCP2000-Source-Data
```

Use the unpacked Source Data directory as the input. When rendering several
figures with `--out-dir`, each figure gets a separate subdirectory and input
record. Figure S1 produces an editable draw.io file. For the extra spatial
and trial inputs used by Figures 4, 6 and 7, see [Data Inputs](data/README.md#figure-inputs).

## Citing This Work

```bibtex
@article{liu2026scp2000,
  title        = {Resolving the phosphoproteome across scales from transcriptomes},
  author       = {Liu, Shuye and Wang, Shentao and Wang, Guan and Liu, Zheming and Gong, Ke},
  journal      = {bioRxiv},
  year         = {2026},
  elocation-id = {2026.11.29.769864},
  doi          = {10.64898/2026.11.29.769864},
  note         = {bioRxiv v1 posted as: Virtual phosphoproteomics systematically maps kinase signaling and therapy response across human cancers},
  url          = {https://www.biorxiv.org/content/10.64898/2026.11.29.769864v2}
}
```

## Contact

Shuye Liu (`liushuye@whu.edu.cn`) · Guan Wang (`guanwang@whu.edu.cn`) · Zheming Liu (`ZhemingLiu@whu.edu.cn`) · Ke Gong (`kegong@whu.edu.cn`, Lead Contact)

## License and Disclaimer

- **Source code**: Software Copyright (c) 2026 Shuye Liu (sole software copyright and intellectual property owner), licensed under [Apache-2.0](LICENSE) ([`10.5281/zenodo.25411523`](https://doi.org/10.5281/zenodo.25411523)).
- **Model weights and SCP2000 Atlas**: [CC BY-NC 4.0](LICENSE-DATA) for non-commercial academic research, with commercial text and data mining reserved (see [`NOTICE`](NOTICE)).
- **Disclaimer**: SCP2000 and its outputs are provided for research use only and are not intended, validated, or approved for clinical diagnosis or treatment decisions.
