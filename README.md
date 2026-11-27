# SCP2000

**Decoding site-specific phosphorylation from transcriptomes maps kinase signaling across human cancers**

Shuye Liu and Ke Gong · Taikang Medical School (School of Basic Medical Sciences), Wuhan University

[Project page](https://hutao-qiqi.github.io/SCP2000/) · [SCP2000 Atlas: data portal](https://scp2000.cloud) · [Model card](MODEL_CARD.md) · Preprint: bioRxiv (2026)

![SCP2000 overview](figures/Figure1.png)

## Overview

SCP2000 is a factorized model that decodes site-specific phosphorylation from RNA. It separates parent-protein abundance from 24 shared kinase modules and from fixed sequence and structural properties of each site, and outputs phosphorylation for 133,113 sites on one unified axis. From the decoded profiles it scores kinase activity and pan-cancer kinase modules for bulk tumors, pseudobulk compartments, single cells and cell lines.

- Trained on 3,951 paired proteogenomic specimens from 3,414 donors across 39 studies.
- Pooled correlation of 0.443 on known sites and 0.317 on held-out sites of measured proteins across 793 validation specimens, which recovers 60.9% of same-aliquot technical-replicate reproducibility.
- Recovers substrate-based activity for 76 kinases and divergent regulation of sites on the same protein across 1,375 proteins.
- Applied to 115,475 bulk transcriptomes and 43.3 million single cells. Decoded tumor–normal kinase shifts reach a median r of 0.716 against measured shifts, versus 0.261 for mRNA.
- Decoded kinase states:
  - expose driver mutations and on-target drug inhibition;
  - predict inhibitor sensitivity across 1,707 cancer cell lines;
  - reveal ligand-addicted cancers that carry no receptor alteration;
  - identify a malignant-cell kinase state that predicts sunitinib-specific benefit in the JAVELIN Renal 101 trial.

## Data download: SCP2000 Atlas

Decoded data are browsed and downloaded at **[scp2000.cloud](https://scp2000.cloud)**:
- decoded phosphorylation and kinase activity for bulk cohorts;
- single-cell kinase module scores;
- online prediction from user-supplied RNA.

## Repository contents

| Path | Content |
|---|---|
| `index.html` | Project page |
| `MODEL_CARD.md` | Inputs, outputs, training data, evaluation and intended use |
| `figures/` | Main figures 1–7 |
| `LICENSE` | MIT License (code) |
| `LICENSE-CC-BY-4.0.md` | CC BY 4.0 (figures and documentation) |

## Resources released with the paper

| Resource | Description |
|---|---|
| Inference package | Command-line and Python interface to decode phosphorylation, kinase activity and module scores from TPM matrices |
| Frozen model weights | SCP2000 v1.0 checkpoint with SHA-256 checksums |
| Site factor loadings | Fixed site representations for 133,113 phosphosites |
| Decoded atlas | Decoded bulk profiles (115,475 transcriptomes) and single-cell module scores (43.3 million cells), downloadable at [scp2000.cloud](https://scp2000.cloud) |
| Tutorials | Notebooks for bulk cohorts, deconvolved tumor compartments and single-cell data |

### Input and output

- **Input:** genes × samples TPM matrix (HGNC symbols). Samples are mapped to 19,938 genes, log2(TPM + 1)-transformed and interpolated onto the frozen training quantile reference.
- **Output:** decoded phosphorylation for 133,113 sites (parent-protein abundance and post-translational terms), kinase activity for 76 kinases, and scores for 24 kinase modules.

## Data sources

SCP2000 was trained and evaluated on public or controlled-access de-identified data:

- **Paired proteogenomic cohorts and pretraining phosphoproteomes:** CPTAC (Proteomic Data Commons), ProteomeXchange (PRIDE, iProX), Zenodo and the National Genomics Data Center.
- **Transcriptomes:** TCGA and TARGET (Genomic Data Commons, UCSC Xena Toil), GTEx v8, DepMap, cBioPortal, ICGC, Treehouse, MET500, CGGA, BeatAML and GEO.
- **Drug response and dependency:** GDSC, CTRP, PRISM and DepMap CRISPR screens.
- **Reverse-phase protein arrays:** The Cancer Proteome Atlas.
- **Treated-patient cohorts:** JAVELIN Renal 101, IMvigor210, I-SPY2 and SCAN-B.

Accessions for every cohort are listed in Supplementary Table S1 of the manuscript.

## Citation

```
Liu S, Gong K. Decoding site-specific phosphorylation from transcriptomes maps kinase
signaling across human cancers. bioRxiv (2026).
```

## License

Code is released under the [MIT License](LICENSE). Figures and documentation are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md).

## Contact

Shuye Liu (liushuye@whu.edu.cn) · Ke Gong (kegong@whu.edu.cn)
