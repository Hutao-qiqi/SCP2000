# SCP2000 v2 Architecture Design & Provenance (`human_shared_program_20261123`)

- **Package ID**: `human_shared_program_20261123` (Rev 2.2 / SCP2000 v2)
- **Software Author & Sole Copyright**: Shuye Liu (`liushuye@whu.edu.cn`, Apache-2.0)
- **Frozen Release Ensemble**: `weights/scp2000_frozen_ensemble.pt`
  - **SHA-256**: `091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7`
  - **Size**: `1,386,994,371` bytes
  - **Ensemble**: 3 independently trained seeds (`seeds = [1, 2, 3]`)
  - **Numerical Precision**: Pure IEEE-754 `float32` (`allow_tf32 = False`, zero `bfloat16`/`float16` autocast)
- **Companion Static Inference Assets**: `weights/scp2000_inference_assets.npz`
- **Referenced By**: `src/shared_program/audit_contract.json` (`design_path`), `src/shared_program/preparation.py` (`REVIEWED_DOCUMENTS["design"]`)

> **Provenance note:** This document codifies the canonical architecture specification, decomposition equations, ensemble contract, and split-isolation firewall of the frozen SCP2000 v2 release (`091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7`) as implemented in `src/scp2000/architecture.py`, `src/shared_program/curriculum.py`, `src/shared_program/sealing.py`, and `src/shared_program/nat204_lock.py`.

---

## 1. Contract Dimensions & Modeling Scope

SCP2000 v2 decodes site-specific human protein phosphorylation directly from transcriptomes (bulk RNA-seq, single-cell pseudobulks, spatial transcriptomics, and upstream H&E-projected transcriptomes) across an open site catalog rather than a closed classification layer:

| Axis / Tensor | Dimension | Implementation Reference |
| :--- | :---: | :--- |
| HGNC transcriptome vocabulary | `19,938` (`18,655` retained protein-coding) | `configs/model_manifest.json` |
| Canonical human Ser/Thr/Tyr phosphosite catalog | `133,113` sites across `9,989` parent proteins | `src/shared_program/audit_contract.json` |
| Core evaluable scored phosphosites | `33,101` | `DEFAULT_N_SCORED_SITES` in `src/scp2000/architecture.py` |
| Shared signaling programs (`K`) | `64` | `CurriculumConfig.program_dim = 64` |
| Sample & condition embedding (`d_c`) | `256` | `CurriculumConfig.condition_dim = 256` |
| Site-tower hidden width / attention heads | `128` / `4` | `CurriculumConfig.hidden_dim = 128`, `attention_heads = 4` |
| Raw site feature blocks | `site_context=63`, `masked_llr=7`, `kinase=404`, `af=27`, `esm_residue=1280` | `src/shared_program/sealing.py`, `audit_contract.json` |
| Bounded residual cap | `<= 0.15` RMS fraction of shared program | `CurriculumConfig.residual_fraction = 0.15` |
| Enzyme activity readouts | `422` HGNC kinases/phosphatases (`K_direct`, `P_pathway`) + `KSEA` / `INKA` | `src/scp2000/inference.py`, `src/scp2000/ksea.py` |

---

## 2. Dual-Tower Architecture (`BatchedSharedProgram`)

`BatchedSharedProgram` (aliased as `SharedProgramDecoder` in `src/scp2000/architecture.py`) implements a dual-tower factorized architecture separating **cellular transcriptional state** from **site-specific sequence and 3D structural identity**.

### 2.1 Sample & Condition Tower (`UnifiedSampleEncoder` + `NativeLineageEncoder`)

- **Inputs**: Frozen CPTAC FIT-z quantile-normalized RNA expression (`19,938` genes) plus RNA-derived biological priors (18 holoenzyme stoichiometry summaries, 32 ligand-receptor signaling axes, 6 literature immediate-early gene tracks, and an optional 28-dim acute feedback prior tail).
- **Mode-Anchored Contrast Encoding (`sample_encoder.anchored`)**:
  - Produces a steady-state cellular embedding `emb` (`[B, 256]`) and an anchored condition displacement `delta_c` (`[B, 256]`) relative to cohort/group reference anchors.
  - Optional `NativeLineageEncoder` produces lineage-aware FiLM conditioning `c_film` (`[B, 256]`).
- **Program Projections**:
  - `U_steady = steady_program(emb)` maps `256 -> 64` steady signaling program activities.
  - `delta_U = condition_program(delta_c)` (`ExactZeroConditionMap`) maps `256 -> 64` dynamic condition program shifts with the hard invariant `delta_c = 0 => delta_U = 0`. When enabled, `MonotoneAcuteFeedbackHead` adds acute feedback program shifts and site deltas under active contrasts.

### 2.2 Sequence-Structure Site Tower (`UnifiedSiteTower` + `BatchedParentAttention`)

- **Inputs**: Per-site local sequence/ESM-2 L33/masked-LLR/kinase-motif features (`local_site`), intra-protein geometry and AlphaFold structural descriptors (`intra_site`), and parent-protein context (`parent_ctx`).
- **Shallow Fusion & Intra-Parent Attention**:
  - `site_tower.compute_shallow(...)` fuses `local_site`, `intra_site`, and `parent_ctx` into `128`-d per-site embeddings.
  - Across the full 133,113-site catalog, `BatchedParentAttention` applies 4-head multi-head self-attention strictly within each parent protein via `ParentBucketPack`, followed by zero-initialized FiLM conditioning (`ZeroInitializedFiLM`) driven by `c_film`.
  - Static site loadings `L_static` (`[S, 64]`) decompose into parent-shared (`L_parent`) and orthogonal intra-protein (`L_intra`) subspaces.
- **Catalog vs. Arbitrary/De Novo Site Decoding**:
  - Pre-indexed 133,113-site / 33,101-site catalog decoding uses `forward_catalogue(...)` (exposed end-to-end through `predict_from_tpm(...)`).
  - Arbitrary, exogenous, or de novo variant residues featurized with `analyses/_shared/denovo_variant/featurize_arbitrary_protein.py` are wrapped in `SiteFeatureBatch` and decoded via `readout = model.forward_site_batch(batch, u_state=...)`, returning a `DecoderReadout` (`Y_total`, `F_parent`, `D_dynamic`).

### 2.3 Training-Only Cross-Modal Bridge & Auxiliary Heads

- **`PTMStateBridge`**: Used solely during Stage-2 trimodal training to align RNA-inferred latent states with observed protein/PTM states on masked parents (`masked_parent_fraction == 0.5`, zero input/target parent overlap). It is strictly excluded at RNA-only inference (`rna_inference_bridge_call_count == 0`, `removed_bridge_rna_D_max_abs_change == 0`).
- **Per-Site FIT-Gated Readout (`compute_site_readout_gate`)**: Smooth shrinkage gate `g(s) = 1[n_obs(s) >= min_obs] * n_obs(s) / (n_obs(s) + min_obs)` computed strictly on `FIT_1890` observations and forced to exact `0.0` for all unseen (S1/S2) sites.
- **Joint Condition Heads**: Optional `ForwardDrugPerturbationHead` (422 kinases, zero baseline) and `SingleCellObsHead` when `enable_joint_cond_heads = True`.

---

## 3. Additive Phosphorylation Decomposition (`Y_total = F + D`)

Every predicted phosphosite value `Y_total` is explicitly factorized into a protein-abundance-coupled term `F` and a dynamic stoichiometry / signaling term `D`:

$$
Y_{\text{total}} = F + D
$$

1. **Parent-Coupled Abundance Term (`F`)**:
   - `F = F_0 + delta_F`, where `F_0` is the RNA-predicted parent-protein abundance baseline (`raw_dp`) and `delta_F = alpha_s * delta_protein` is the learned site-specific parent-protein slope predicted by `alpha_head` (and optional `ComplexBufferingProteinHead` / `alpha_post_head` when `enable_prot_stoich_split = True`).
   - Gradient isolation contract: `F`-loss gradients never update `D`-exclusive parameters (`D_exclusive_gradient_norm_from_F_loss == 0`, `F_intervention_D_max_abs_change == 0`).
2. **Dynamic Site-Specific Signaling Term (`D`)**:
   - `D = D_shared + D_residual (+ D_readout + D_acute)`:
     - `D_shared = D_steady + D_condition`, where `D_steady = U_steady · L_static` (`D_steady_parent + D_steady_intra`) and `D_condition` captures anchored condition-dependent shifts `delta_U · L_cond`.
     - `D_residual` is projected onto the orthogonal complement of the shared program basis and RMS-bounded to at most `15%` of the shared-program amplitude (`bounded_residual`, `residual_fraction <= 0.15`).
3. **Output Scaling & Uncentered Reporting**:
   - Production inference (`scp2000 predict` / `predict_from_tpm` / Atlas v2 shards) emits uncentered `float32` matrices (`within_cohort_center = False`) for `Y_total`, `F`, `D`, `D_shared`, `F_0`, `422` enzyme activities (`K_direct`, `P_pathway`), and `KSEA`.

---

## 4. 3-Seed `float32` Frozen Ensemble & Verification Contract

- **Curriculum Training**: Three independent seeds (`seed = 1, 2, 3`) are trained through the 3-stage curriculum (`train_curriculum_seed` in `src/shared_program/curriculum.py`):
  - **Stage 1**: Steady-state dual-tower warmstart and within-parent / within-study supervision.
  - **Stage 2**: Anchored condition contrast, cross-study drift regularization, VICReg program decorrelation, and trimodal `PTMStateBridge` alignment.
  - **Stage 3**: Joint fine-tuning and out-of-fold calibration.
- **Ensemble Aggregation**: At inference time, all three `BatchedSharedProgram` checkpoints inside `weights/scp2000_frozen_ensemble.pt` are loaded with `strict=True` via safe deserialization (`_safe_torch_load`), verified against the pinned SHA-256 (`091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7`), and averaged in pure IEEE-754 `float32`.
- **Deterministic Numerical Parity**:
  - `configure_deterministic_float32()` disables TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`) and prohibits `bfloat16`/`float16` autocast (`tests/test_sdk_and_cli.py`).
  - Frozen CPTAC FIT-z piecewise quantile normalization guarantees exact `0.0` sample-permutation error (`max_abs_diff == 0.0`) independent of batch ordering or cohort composition.

---

## 5. Strict Split Firewall (`FIT_1890 / DEV_475 / VAL_793 / NAT_204`)

SCP2000 v2 enforces a four-way zero-leakage cohort firewall across the 3,362 CPTAC human proteogenomic profiles (`configs/model_manifest.json`, `src/shared_program/sealing.py`, `src/shared_program/nat204_lock.py`, `src/shared_program/preparation.py`):

| Split | Profiles | Tissue / Cohort Scope | Permitted Operations | Hard Prohibitions |
| :--- | :---: | :--- | :--- | :--- |
| **`FIT_1890`** | `1,890` | CPTAC primary tumors | Parameter training, CPTAC FIT-z quantile knots, PPCA/JIVE bases, `site_readout_gate` counts | Never overlaps `DEV_475`, `VAL_793`, or `NAT_204` |
| **`DEV_475`** | `475` | CPTAC primary tumors | Hyperparameter tuning, ablation gates, checkpoint selection | Never used for parameter updates, normalization knots, or site-gate counts |
| **`VAL_793`** | `793` | Held-out CPTAC primary tumors | Post-freeze blind primary-tumor evaluation only | Zero touch during training, feature scaling, or model selection |
| **`NAT_204`** | `204` | Paired normal adjacent tissues (`PDC000128`: 75 CCRCC; `PDC000149`: 102 LUAD; `PDC000271`: 27 PDAC) | Sealed blind normal-tissue evaluation only (`NAT_CASE_PAIRING.tsv` SHA-256 `ccc0b22a958fcd0d226f1f9ce26f02a269284227cdb7c76c81b50d62dedd7d90`) | Metadata-only seal; zero expression/PTM arrays opened during preparation |

### 5.1 Enforcement Mechanisms

1. **Metadata-Only Holdout Sealing (`src/shared_program/sealing.py`, `preparation.py`)**:
   - `verify_seal_bundle(..., require_production=True)` recomputes SHA-256 digests and membership/alias disjointness from scratch, never trusts a precomputed `passed` flag, and blocks tampered artifacts, unauthorized holdout flags, or unsealed engineering bundles.
2. **Normal-Tissue Pretraining Exclusion (`src/shared_program/nat204_lock.py`)**:
   - `mask_ptm_only_normal_tissue_columns` and `assert_zero_normal_tissue_studies` enforce zero normal-organ exposure during training by blocking all 11 PTM-only normal-tissue studies (`PDC000199`, `PDC000220`, `PDC000462`, `PDC000520`, `PDC000564`, `PDC000589`, `PDC000591`, `PDC000649`, `PDC000696`, `multifocal_hcc_2025`, `phoscancer_HCC_cnhpp`) and any normal/NAT/paratumor sample types.
3. **Unseen-Site Firewall**:
   - Held-out unseen sites (S1/S2 tiers) are excluded from FIT supervision and all derived statistics; `compute_site_readout_gate` sets `g(s) = 0.0` identically for every non-S0 site.
