# Model card: SCP2000 v1.0

## Model

SCP2000 is a factorized transcriptome-to-phosphoproteome decoder. A sample module maps RNA to parent-protein abundance and to 24 shared kinase modules. A site module encodes each phosphosite from fixed features:
- ESM2 embeddings of the parent protein and the 15-residue site window;
- 15 site attributes;
- Kinase Library position-specific scoring matrices;
- 22 AlphaFold exposure features across 11,329 structures, gated by kinase family;
- FunMap co-regulation priors.

The site module is pretrained on mass-spectrometry profiles and frozen during RNA alignment. Decoded phosphorylation is the sum of a parent-protein abundance term and a post-translational term.

## Inputs

- Bulk, pseudobulk, deconvolved-compartment or cell-line RNA as TPM, using HGNC gene symbols.
- Preprocessing:
  1. map to 19,938 genes;
  2. log2(TPM + 1);
  3. per-sample interpolation onto a frozen training quantile reference (1,001 knots);
  4. standardization and clipping to ±8.

## Outputs

- Decoded phosphorylation for 133,113 sites.
- Substrate-based activity for 76 kinases.
- Scores for 24 pan-cancer kinase modules.

## Training data

3,951 paired RNA-sequencing and mass-spectrometry specimens from 3,414 donors across 39 proteogenomic studies. They span 19,938 genes, 14,277 proteins and 132,147 measured phosphosites on a unified 133,113-site axis.

## Evaluation

| Metric | Value |
|---|---|
| Pooled correlation, known sites (793 validation specimens) | 0.443 |
| Pooled correlation, held-out sites of measured proteins | 0.317 |
| Fraction of same-aliquot technical-replicate reproducibility | 60.9% |
| Fold over separate-aliquot agreement of the same tumors | 2.42× |
| Kinases with recovered substrate-based activity (median r) | 76 (0.415) |
| Median r with measured tumor–normal kinase shifts | 0.716 (mRNA 0.261) |

## Intended use

Research use. SCP2000 infers kinase signaling states in transcriptomic cohorts, clinical trials, cell-line screens and single-cell atlases that lack phosphoproteomic measurements.
