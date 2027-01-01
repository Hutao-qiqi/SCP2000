"""Resolve deterministic, seal-checked workspace input manifests for training and evaluation.

Enumerates and deduplicates existing input files across configured environment
roots for univariate training, multi-domain evaluation, and unified pipeline
execution, then writes sorted manifest and path-list records. Enforces regular-
expression holdout seals and the normal-adjacent-tissue denylist before emitting
any path, safeguarding blind-set integrity and reproducible provenance tracking.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import csv
import os
from pathlib import Path
import posixpath
import re


SEALED_RE = re.compile(
    r"(^|/)v101_heldout(/|$)"
    r"|(^|/)v10_heldout793_forecast_[^/]*/B/(acceptance/|V1_0_VAL|VAL_PREDICT)"
    r"|val_?793|val_rna\.npy|val_target\.npy|new_sealed_val"
    r"|cptac_nat(?![a-z])|NAT_CASE_PAIRING|nat_identity|nat204"
    r"|PXD015943|PXD068672|PXD070680|benchmarkin"
    r"|(^|/)stage1_site_divergence_benchmark_20261120/(?!code/|metadata/)[^/]+/"
    r"|spatial_prep|supplement_1_1_spatial",
    re.IGNORECASE,
)
SEALED_ALLOW = ("experiments/atlas/v2_nat204_freeze_20261123/",)
PROGRAM_INTERMEDIATES_REL = "experiments/bulk/human_shared_program_20261123/intermediates"
EXPERT_RUNS_REL = "experiments/expert_runs"
_PLACEHOLDER_PREFIX = "/set_SCP2000_RAW_COHORTS_ROOT/"


def is_sealed_rel(rel: str) -> bool:
    raw = rel.replace("\\", "/")
    if ".." in raw.split("/"):
        return True
    normalized = posixpath.normpath(raw).lstrip("/")
    if ".." in normalized.split("/"):
        return True
    return (not normalized.startswith(SEALED_ALLOW)) and (SEALED_RE.search(normalized) is not None)


def _candidate_base_dirs(ws: Path, default_rel: str, env_vars: Sequence[str]) -> list[tuple[Path, bool]]:
    """Return deduplicated (base_dir, allow_external) roots checking env overrides and default_rel."""
    candidates: list[tuple[Path, bool]] = []
    seen: set[Path] = set()
    for env_var in env_vars:
        raw_val = os.environ.get(env_var, "").strip()
        if not raw_val:
            continue
        env_path = Path(raw_val).expanduser()
        base = env_path if env_path.is_absolute() else (ws / raw_val.strip("/"))
        if base not in seen:
            seen.add(base)
            candidates.append((base, env_path.is_absolute()))
    default_base = ws / default_rel.strip("/")
    if default_base not in seen:
        seen.add(default_base)
        candidates.append((default_base, False))
    return candidates


def collect_v2_pipeline_inputs(
    ws: Path,
    *,
    include_eval_4d: bool = True,
    include_wave3: bool = True,
    extra_files: Sequence[os.PathLike | str] = (),
    extra_dirs: Sequence[os.PathLike | str] = (),
) -> list[str]:
    """Return sorted, existing, unlocked input paths for v2 training and evaluation."""
    ws = Path(ws)
    ws_real = ws.resolve()
    deny_paths: set[Path] = set()
    deny_tsv = ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv"
    if deny_tsv.is_file():
        with deny_tsv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                raw_entry = (row.get("path") or "").strip()
                if not raw_entry or raw_entry.rstrip("/") == "/set_SCP2000_RAW_COHORTS_ROOT":
                    continue
                if raw_entry.startswith(_PLACEHOLDER_PREFIX):
                    candidate = ws / raw_entry[len(_PLACEHOLDER_PREFIX):].lstrip("/")
                else:
                    entry_path = Path(raw_entry)
                    candidate = entry_path if entry_path.is_absolute() else (ws / raw_entry.lstrip("/"))
                deny_paths.add(candidate)
                try:
                    deny_paths.add(candidate.resolve())
                except OSError:
                    pass

    out_paths: set[str] = set()

    def _is_denied(candidate: Path) -> bool:
        if not deny_paths:
            return False
        variants = [candidate]
        try:
            resolved = candidate.resolve()
            if resolved != candidate:
                variants.append(resolved)
        except OSError:
            pass
        for variant in variants:
            if variant in deny_paths:
                return True
            for parent in variant.parents:
                if parent in deny_paths:
                    return True
        return False

    def _to_rel(path_val: Path | str) -> str | None:
        raw_str = str(path_val).strip()
        if not raw_str:
            return None
        path_obj = Path(raw_str)
        if not path_obj.is_absolute():
            rel_raw = raw_str.replace("\\", "/")
        else:
            ws_prefix = str(ws).rstrip("/") + "/"
            ws_real_prefix = str(ws_real).rstrip("/") + "/"
            if raw_str.startswith(ws_prefix):
                rel_raw = raw_str[len(ws_prefix):].replace("\\", "/")
            elif raw_str.startswith(ws_real_prefix):
                rel_raw = raw_str[len(ws_real_prefix):].replace("\\", "/")
            else:
                try:
                    resolved_str = str(path_obj.resolve())
                    if resolved_str.startswith(ws_real_prefix):
                        rel_raw = resolved_str[len(ws_real_prefix):].replace("\\", "/")
                    else:
                        return None
                except OSError:
                    return None
        if ".." in rel_raw.split("/"):
            raise ValueError(f"Path traversal component '..' is forbidden: {raw_str}")
        rel = posixpath.normpath(rel_raw).lstrip("/")
        if ".." in rel.split("/"):
            raise ValueError(f"Path traversal component '..' is forbidden: {raw_str}")
        if not rel or rel == ".":
            return None
        return rel

    def _add_file(path_val: Path | str, *, allow_external: bool = False) -> None:
        rel = _to_rel(path_val)
        if rel is not None:
            if is_sealed_rel(rel):
                return
            if not include_eval_4d and Path(rel).name == "V1_T2_ALL_ROWS.npz":
                return
            full_path = ws / rel
            if _is_denied(full_path):
                return
            try:
                if not full_path.is_file():
                    return
                resolved_full = full_path.resolve()
                try:
                    resolved_rel = resolved_full.relative_to(ws_real).as_posix()
                except ValueError:
                    if SEALED_RE.search(resolved_full.as_posix()) is not None:
                        return
                else:
                    if is_sealed_rel(resolved_rel):
                        return
                if _is_denied(resolved_full):
                    return
            except OSError:
                return
            out_paths.add(rel)
            return

        if not allow_external:
            return
        ext_path = Path(str(path_val).strip()).expanduser()
        if not ext_path.is_absolute():
            return
        if SEALED_RE.search(ext_path.as_posix()) is not None:
            return
        if not include_eval_4d and ext_path.name == "V1_T2_ALL_ROWS.npz":
            return
        if _is_denied(ext_path):
            return
        try:
            if not ext_path.is_file():
                return
            resolved_ext = ext_path.resolve()
            if SEALED_RE.search(resolved_ext.as_posix()) is not None or _is_denied(resolved_ext):
                return
        except OSError:
            return
        out_paths.add(str(resolved_ext))

    def _add_dir(
        dir_val: Path | str,
        max_files: int = 4000,
        include_dotfiles: bool = False,
        *,
        allow_external: bool = False,
    ) -> None:
        dir_path = Path(str(dir_val).strip()).expanduser()
        base_dir = dir_path if dir_path.is_absolute() else (ws / str(dir_val).strip("/"))
        if not base_dir.is_dir():
            return
        added_count = 0
        for dirpath, dirnames, filenames in os.walk(base_dir, followlinks=True):
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name not in (".git", "__pycache__", ".pytest_cache")
                and (include_dotfiles or not name.startswith("."))
            )
            for filename in sorted(filenames):
                if filename.endswith(".pyc") or (not include_dotfiles and filename.startswith(".")):
                    continue
                file_path = Path(dirpath) / filename
                _add_file(file_path, allow_external=allow_external)
                added_count += 1
                if added_count >= max_files:
                    return

    def _add_subpath(
        subpath: str,
        *,
        default_rel: str,
        env_vars: Sequence[str],
        is_dir: bool = False,
    ) -> None:
        clean_sub = subpath.strip("/")
        for base_dir, allow_ext in _candidate_base_dirs(ws, default_rel, env_vars):
            target = base_dir / clean_sub
            if is_dir:
                _add_dir(target, allow_external=allow_ext)
            else:
                _add_file(target, allow_external=allow_ext)

    # 1. Core training, static feature caches, official DEV scoring & shared bridge modules
    core_files = [
        "00_planning/agent_board/briefs/TRUTH_LOCK.tsv",
        "reference/uniprot_reviewed_human.tsv",
        "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
        "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        "01_data/pathway_prior/raw/h.all.v2025.1.Hs.symbols.gmt",
        "01_data/pathway_prior/raw/phosphonetworks/motifLogo.tar",
        "01_data/pathway_prior/raw/progeny_20261121/progeny_human_top500.tsv",
        "01_data/pathway_prior/raw/signor_20261121/signor_human_9606.tsv",
        "01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv",
        "experiments/atlas/atlas_bulk_phospho_complete_20261024/intermediates/tmp/full_v2/rna/GEO.GSE100327.h5",
        "experiments/atlas/atlas_bulk_phospho_complete_20261024/results/runs/full_v2/site_annotation.tsv",
        "experiments/bulk/scp2000_release_20261020/results/scp2000/shared/parent_mapping.tsv",
        "experiments/bulk/scp2000_release_20261020/results/scp2000/RESULTS.md",
        "experiments/bulk/scp2000_release_20261020/results/scp2000/USAGE.md",
        "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv",
        "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv",
        "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE/PARENT_ABUNDANCE_FIT.npy",
        "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE/PARENT_ABUNDANCE_DEV.npy",
        "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE/ROWS.tsv",
        "experiments/bulk/t3_named_switch_prereg_20261121/results/SWITCH_LOCK.tsv",
        "experiments/bulk/v10_heldout793_forecast_20261122/PACKAGE.yaml",
        "experiments/bulk/v11_expert1_sitetower_20261122/act_seed123/V11_ACT_DEV_PREDICTIONS.npz",
        "experiments/bulk/v2_phase2_multidomain_cache_20261125/PHASE2_DATA_MANIFEST.json",
        "experiments/bulk/v2_phase2_multidomain_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv",
        "experiments/bulk/v2_phase2_multidomain_cache_20261125/phase2_multidomain_cache.npz",
        "experiments/bulk/v2_phase21_full_human_cache_20261125/PHASE21_DATA_MANIFEST.json",
        "experiments/bulk/v2_phase21_full_human_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv",
        "experiments/bulk/v2_phase21_full_human_cache_20261125/phase21_full_human_cache.npz",
        "experiments/bulk/v2_phase21_rppa772_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS_DUAL810.tsv",
        "experiments/bulk/v2_phase21_rppa772_cache_20261125/phase21_full_human_cache.npz",
        "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz",
        "experiments/paper_materials_20261116/baselines_v4split/eval/meta.npz",
        "01_data/pathway_prior/raw/phosphonetworks/motifMatrix.csv",
        "01_data/pathway_prior/raw/phosphonetworks/motifSite.csv",
        "01_data/pathway_prior/raw/phosphonetworks/rawKSI.csv",
        "01_data/pathway_prior/raw/phosphonetworks/refKSI.csv",
        "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json",
        "experiments/paper_materials_20261116/baselines_v4split/inputs/rna_preprocessing.npz",
        "experiments/bulk/pretrain_data_v1_20261113/matrix/SAMPLES.tsv",
        "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv",
        "experiments/bulk/pretrain_data_v1_20261113/matrix/TRAINING_TO_PHYSICAL.tsv",
        "experiments/bulk/pretrain_data_v1_20261113/matrix/centred_observed.npy",
        "experiments/bulk/pretrain_data_v1_20261113/matrix/intensity_centred.npy",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L16_protein_mean.f16",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L16_sites.f16",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L22_protein_mean.f16",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L22_sites.f16",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L33_protein_mean.f16",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L33_sites.f16",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/MANIFEST.json",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/PROGRESS.json",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/proteins.tsv",
        "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/sites.tsv",
        "reference/cohort_materials_metadata.tsv",
        "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/METACELL_INPUT.npz",
        "experiments/bulk/v2_cd4_holdout_split_20261127/METACELL_HOLDOUT_INPUT.npz",
        "experiments/bulk/v2_cd4_holdout_split_20261127/cd4_frozen_release_split_pack.npz",
        "experiments/bulk/v2_cd4_holdout_split_20261127/SPLIT_PROVENANCE.json",
        "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz",
        "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv",
    ]
    for core_file in core_files:
        _add_file(core_file)

    for program_interm_file in (
        "v2_full_parent_pool/parent_pool.npz",
    ):
        _add_subpath(
            program_interm_file,
            default_rel=PROGRAM_INTERMEDIATES_REL,
            env_vars=("SCP2000_INTERMEDIATES_ROOT",),
            is_dir=False,
        )

    for expert_run_file in (
        "agy_v2_20261124_191155_m2_m3_full_4variants_seed1bridge0_1/seed1_no_ptm_bridge_dev_pred.npz",
        "agy_v2_20261124_191155_m2_m3_full_4variants_seed1bridge1_0/seed1_full_v2_dev_pred.npz",
        "expert_20261122_141315_44992692164_1_scp_a6000_10/EXPERT_RUN.json",
        "expert3_v4_cell_ledger/44366085748/attempt_1/ledger/server_only/FORMAL_V4_FIT_CELL_PERMISSION.npz",
        "agy_atlas_20261123_214244_atlas_v10_w1_b001_002_a800/cohorts/DepMap26Q1.Adrenal_Gland.v1_0_133113.h5",
        "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json",
        "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/server_only/canonical_formal/DEV_F32.npy",
        "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/server_only/canonical_formal/FIT_F32.npy",
    ):
        _add_subpath(
            expert_run_file,
            default_rel=EXPERT_RUNS_REL,
            env_vars=("SCP2000_EXPERT_RUNS_ROOT", "SCP2000_INTERMEDIATES_ROOT"),
            is_dir=False,
        )

    for core_dir in (
        "experiments/atlas/v2_nat204_freeze_20261123",
        "experiments/bulk/fm_midlayer_cache_20261124/game_groups",
        "experiments/bulk/stage1_site_divergence_benchmark_20261120/code",
        "experiments/bulk/stage1_site_divergence_benchmark_20261120/metadata",
        "experiments/bulk/trans_sample_tower_20261121",
        "experiments/bulk/v10_heldout793_forecast_20261122/B",
        "experiments/bulk/v10_heldout793_forecast_20261122/B2",
        "experiments/bulk/v10_heldout793_forecast_20261122/v101_dev",
    ):
        _add_dir(core_dir)

    for program_interm_dir in (
        "preparation/45128484768_1",
        "public_priors",
    ):
        _add_subpath(
            program_interm_dir,
            default_rel=PROGRAM_INTERMEDIATES_REL,
            env_vars=("SCP2000_INTERMEDIATES_ROOT",),
            is_dir=True,
        )

    _add_subpath(
        "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD",
        default_rel=EXPERT_RUNS_REL,
        env_vars=("SCP2000_EXPERT_RUNS_ROOT", "SCP2000_INTERMEDIATES_ROOT"),
        is_dir=True,
    )

    trans_tower_dir = ws / "experiments/bulk/trans_sample_tower_20261121"
    if trans_tower_dir.is_dir():
        for backup_file in sorted(trans_tower_dir.rglob("*.bak*")):
            out_paths.discard(backup_file.relative_to(ws).as_posix())

    s1_top = ws / "experiments/bulk/stage1_site_divergence_benchmark_20261120"
    if s1_top.is_dir():
        for entry in sorted(s1_top.iterdir()):
            if entry.is_file():
                _add_file(entry)

    if include_eval_4d or include_wave3:
        eval_files = [
            "01_data/03_results/atlas/database/atlas.sqlite",
            "01_data/03_results/atlas/bulk/depmap_26q1_frozen_v1/rna_reference_quantile.h5",
            "01_data/03_results/atlas/bulk/geo_drug_grade_a_v1/GEO_DRUG_GRADE_A_INTERVENTION_CONTEXTS.tsv",
            "01_data/functional_genomics/raw/depmap_26q1/CRISPRGeneEffect.csv",
            "01_data/functional_genomics/raw/depmap_26q1/Model.csv",
            "experiments/bulk/measured_parent_benchmark_20261125/MEASURED_PARENT_PROTEIN_EXCLUSION_LIST.tsv",
            "reference/cohort_materials_metadata.tsv",
            "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv",
            "shared_data/single_cell/model_input_phospho_panel/results/model_input/phospho_target_table.tsv",
            "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy",
            "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/METACELL_INPUT.npz",
            "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz",
            "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv",
            "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_RNA.npz",
            "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_F0_ALIGNED.npz",
            "reference_atlas-main/SCP2000_MAIN/releases/scp2000_main_m22_uniprot_20260928/site_table.tsv",
            "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/splits/external_247_106.npz",
            "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_target.npy",
            "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_observed.npy",
            "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_samples.tsv",
            "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/sites.tsv",
        ]
        if include_eval_4d:
            eval_files.append("experiments/bulk/v10_heldout793_forecast_20261122/B2/V1_T2_ALL_ROWS.npz")
        for eval_file in eval_files:
            _add_file(eval_file)

        for eval_dir in (
            "01_data/drug_response/raw",
            "experiments/bulk/atlas_discovery_20261125",
            "experiments/bulk/drug_perturbation_readout_20261024/metadata",
            "experiments/bulk/drug_perturbation_readout_20261024/results",
            "experiments/bulk/measured_parent_benchmark_20261125/code",
            "shared_data/single_cell/h5ad_public_cohort_matrices/results",
        ):
            _add_dir(eval_dir)

        dim1_paired_cohorts = {
            "Paired.breast_apollo_2025_rna_protein_phospho_raw_unimputed.tumor",
            "Paired.pediatric_brain_pilot.tumor",
            "Paired.uterus_dou2020.tumor",
            "Paired.uterus_dou2020.normal",
            "Paired.throat_huang2021.tumor",
            "Paired.throat_huang2021.normal",
            "Paired.lung_satpathy2021.tumor",
            "Paired.lung_satpathy2021.normal",
            "Paired.wilms_2025.tumor",
            "Paired.wilms_2025.normal",
            "Paired.multifocal_hcc_2025.tumor",
            "Paired.multifocal_hcc_2025.normal",
        }
        dim1_ext_products = (
            "breast_apollo_2025_rna_protein_phospho_raw_unimputed",
            "pediatric_brain_pilot",
            "PDC000125", "PDC000126",
            "PDC000221", "PDC000222",
            "PDC000232", "PDC000234",
            "wilms_2025",
            "multifocal_hcc_2025",
        )
        spatial_dev_non_heldout_files = (
            "experiments/bulk/spatial_phospho/docs/endometrial_targets.tsv",
            "experiments/bulk/spatial_phospho/docs/epitope_site_mapping.tsv",
            "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/v1_pred/V1_0_PREDICTIONS.npz",
            "01_data/02_processed/spatial/breast_gse327983_20261015/paired_rna_counts.parquet",
            "01_data/02_processed/spatial/breast_gse327983_20261015/paired_unit_metadata.tsv",
            "01_data/02_processed/spatial/hnscc_geomx_20261015/hnscc_rna_normalized_log_expression.parquet",
        )
        for spatial_file in spatial_dev_non_heldout_files:
            _add_file(spatial_file)

        for spatial_expert_file in (
            "spatial_resume_inputs/44126696270/inputs/GSE327983_packet.npz",
            "spatial_resume_inputs/44126696270/inputs/HNSCC_packet.npz",
            "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/GSE327983_comp_microenv_pair_on_seed1.npz",
            "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/GSE327983_comp_microenv_pair_on_seed2.npz",
            "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/GSE327983_comp_microenv_pair_on_seed3.npz",
            "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/HNSCC_comp_microenv_pair_on_seed1.npz",
            "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/HNSCC_comp_microenv_pair_on_seed2.npz",
            "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/HNSCC_comp_microenv_pair_on_seed3.npz",
        ):
            _add_subpath(
                spatial_expert_file,
                default_rel=EXPERT_RUNS_REL,
                env_vars=("SCP2000_EXPERT_RUNS_ROOT", "SCP2000_INTERMEDIATES_ROOT"),
                is_dir=False,
            )

        idx_tsv = ws / "experiments/bulk/atlas_discovery_20261125/01_index_and_overview/ATLAS_INDEX_FULL.tsv"
        cur_tsv = ws / "experiments/bulk/drug_perturbation_readout_20261024/results/curated_contrasts.tsv"
        cur_cohorts: set[str] = set()
        if cur_tsv.is_file():
            with cur_tsv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    cohort = (row.get("cohort") or "").strip()
                    if cohort:
                        cur_cohorts.add(cohort)
                        _add_file(f"01_data/03_results/atlas/bulk/geo_perturbation_rna_cache/{cohort}.h5")
                        _add_file(f"experiments/atlas/atlas_bulk_phospho_complete_20261024/intermediates/tmp/full_v2/rna/{cohort}.h5")

        if idx_tsv.is_file():
            with idx_tsv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    cohort_id = (row.get("cohort_id") or "").strip()
                    h5_path = (row.get("h5_path") or "").strip()
                    if not h5_path:
                        continue
                    if cohort_id in dim1_paired_cohorts or cohort_id.startswith("DepMap") or cohort_id in cur_cohorts:
                        _add_file(h5_path)
                        if cohort_id in dim1_paired_cohorts:
                            _add_file(f"experiments/atlas/atlas_bulk_phospho_complete_20261024/intermediates/tmp/full_v2/rna/{cohort_id}.h5")

        manifest_candidates = (
            ws / "experiments/atlas/atlas_v1_0/ATLAS_BULK_MANIFEST.tsv",
            ws / "reference/ATLAS_BULK_MANIFEST.tsv",
            ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/ATLAS_BULK_MANIFEST.tsv",
        )
        man_tsv = next((path for path in manifest_candidates if path.is_file()), None)
        if man_tsv is not None:
            with man_tsv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    cohort_id = (row.get("cohort_id") or "").strip()
                    expr_path = (row.get("expression_path") or "").strip()
                    if cohort_id in dim1_paired_cohorts and expr_path:
                        _add_file(expr_path)
                        expr_dir = Path(expr_path).parent
                        for sibling_name in ("cohort.json", "samples.tsv"):
                            if (expr_dir / sibling_name).is_file():
                                _add_file(expr_dir / sibling_name)

        paired_cohorts_dir = ws / "01_data/02_processed/bulk/multi_omics/paired_cohorts"
        if paired_cohorts_dir.is_dir():
            for ext_prod in dim1_ext_products:
                cohort_dir = paired_cohorts_dir / ext_prod
                if not cohort_dir.is_dir():
                    continue
                for sub_name in ("tables", "reports", "scripts", "matrices"):
                    sub_dir = cohort_dir / sub_name
                    if sub_dir.is_dir():
                        for sub_file in sorted(sub_dir.iterdir()):
                            if sub_file.is_file():
                                _add_file(sub_file)
                for top_file in sorted(cohort_dir.iterdir()):
                    if top_file.is_file():
                        _add_file(top_file)

    for extra_dir in extra_dirs:
        dir_str = str(extra_dir).strip()
        if not dir_str:
            continue
        dir_path = Path(dir_str).expanduser()
        resolved_dir = dir_path if dir_path.is_absolute() else (ws / dir_str.strip("/"))
        if resolved_dir.is_file():
            _add_file(resolved_dir, allow_external=dir_path.is_absolute())
        elif resolved_dir.is_dir():
            _add_dir(resolved_dir, allow_external=dir_path.is_absolute())

    for extra_file in extra_files:
        path_str = str(extra_file).strip()
        if not path_str:
            continue
        _add_file(path_str)
        if path_str.endswith(".pt") and "BUNDLE" in Path(path_str).name.upper():
            bundle_path = Path(path_str) if Path(path_str).is_absolute() else (ws / path_str)
            if bundle_path.is_file():
                try:
                    import torch
                    bundle_obj = torch.load(bundle_path, map_location="cpu", weights_only=False)
                    for seed_entry in bundle_obj.get("seeds", []):
                        if seed_entry.get("ckpt_path"):
                            _add_file(str(seed_entry["ckpt_path"]))
                except Exception:
                    pass

    return sorted(out_paths)


def write_list_inputs_file(
    out_file: Path | str,
    rel_paths: Iterable[str],
    root_prefix: Path | str | None = None,
) -> int:
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if root_prefix is not None and str(root_prefix).strip():
        resolved_prefix = str(root_prefix).strip()
    else:
        resolved_prefix = (
            os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
            or os.environ.get("SCP_ROOT", "").strip()
        )
    prefix = resolved_prefix.rstrip("/")
    lines: list[str] = []
    for raw_path in rel_paths:
        item = str(raw_path).strip()
        if not item:
            continue
        if item.startswith("/") or not prefix:
            lines.append(item)
        else:
            lines.append(f"{prefix}/{item.lstrip('/')}")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def collect_v2_input_files(
    ws: Path,
    *,
    mode: str = "unified",
    ckpts: Sequence[os.PathLike | str] = (),
    reuse_bundle: os.PathLike | str = "",
    esm2_cache_dir: str = "",
    game_groups_dir: str = "",
    multidomain_cache_dir: str = "",
    extra_files: Iterable[os.PathLike | str] = (),
) -> list[str]:
    extras: list[os.PathLike | str] = list(extra_files)
    for ckpt in ckpts:
        if ckpt:
            extras.append(str(ckpt).split("=", 1)[-1])
    if reuse_bundle:
        extras.append(reuse_bundle)
    custom_dirs: list[os.PathLike | str] = [
        dir_val
        for dir_val in (esm2_cache_dir, game_groups_dir, multidomain_cache_dir)
        if str(dir_val).strip()
    ]
    return collect_v2_pipeline_inputs(
        ws,
        include_eval_4d=(mode in ("4d", "unified")),
        include_wave3=(mode == "unified"),
        extra_files=extras,
        extra_dirs=custom_dirs,
    )


def write_input_manifest(
    out_path: Path | str,
    paths_rel: Sequence[str],
    ws: Path | str | None = None,
) -> int:
    count = write_list_inputs_file(out_path, paths_rel, root_prefix=ws)
    print(f"[list-inputs] Wrote {count} verified non-sealed input paths -> {out_path}", flush=True)
    return 0
