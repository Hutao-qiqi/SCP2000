"""Automated SDK, CLI, preprocessing safety, spatial ODE fallback, and parity tests for SCP2000."""
from __future__ import annotations

import builtins
import inspect
import json
import re
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import scp2000
from scp2000 import (
    DEFAULT_BUNDLE_SHA256,
    DEFAULT_PHOENIX_FLOW_SHA256,
    compute_inka,
    compute_ksea,
    fit_ppca_basis_from_training_tumors,
    integrate_conditional_flow_ode,
    load_model_manifest,
    normalize_he_tiles_uint8,
    normalize_tpm_array,
    normalize_tpm_matrix,
    predict_from_tpm,
    resolve_assets_path,
    resolve_bundle_path,
    sample_tile_conditional_expectation,
)
from scp2000.cli import main as cli_main


class TestSdkAndCli(unittest.TestCase):
    def test_version_and_manifest(self) -> None:
        self.assertEqual(scp2000.__version__, "2.0.0")
        self.assertEqual(len(DEFAULT_BUNDLE_SHA256), 64)
        self.assertEqual(len(DEFAULT_PHOENIX_FLOW_SHA256), 64)
        manifest = load_model_manifest()
        self.assertIsInstance(manifest, dict)

    def test_normalize_forbids_silent_synthetic_fallback(self) -> None:
        rng = np.random.default_rng(7)
        arr = rng.uniform(0.0, 250.0, size=(4, 16)).astype(np.float32)
        old_assets = os.environ.pop("SCP2000_ASSETS_PATH", None)
        old_bundle = os.environ.pop("SCP2000_BUNDLE_PATH", None)
        old_data = os.environ.pop("SCP2000_DATA_ROOT", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["SCP2000_DATA_ROOT"] = tmp
                with self.assertRaises(FileNotFoundError):
                    normalize_tpm_array(arr)
                # Explicit allow_synthetic_reference=True warns and enforces 0.0 permutation error
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    norm_a = normalize_tpm_array(arr, allow_synthetic_reference=True)
                    self.assertTrue(any("unit testing only" in str(w.message) for w in caught))
                perm = np.array([2, 0, 3, 1])
                norm_p = normalize_tpm_array(arr[perm], allow_synthetic_reference=True)
                self.assertEqual(float(np.max(np.abs(norm_a[perm] - norm_p))), 0.0)
        finally:
            if old_assets is not None:
                os.environ["SCP2000_ASSETS_PATH"] = old_assets
            if old_bundle is not None:
                os.environ["SCP2000_BUNDLE_PATH"] = old_bundle
            if old_data is not None:
                os.environ["SCP2000_DATA_ROOT"] = old_data
            else:
                os.environ.pop("SCP2000_DATA_ROOT", None)

    def test_normalize_with_cptac_piecewise_knots_npz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            knots_npz = tmp_p / "ref_knots.npz"
            vocab = np.array(["EGFR", "MAPK1", "AKT1", "STAT3"], dtype=str)
            np.savez(
                knots_npz,
                vocab=vocab,
                alias_keys=np.array(["ERBB1", "ERK2"], dtype=str),
                alias_vals=np.array(["EGFR", "MAPK1"], dtype=str),
                src_knots=np.linspace(0.0, 14.0, 15, dtype=np.float64),
                dst_knots=np.linspace(0.0, 12.0, 15, dtype=np.float64),
                fit_gene_mean=np.array([4.0, 5.0, 4.5, 5.5], dtype=np.float32),
                fit_gene_sd=np.array([1.2, 0.9, 1.0, 1.1], dtype=np.float32),
            )
            df_in = pd.DataFrame(
                [[120.0, 15.0], [45.0, 90.0], [30.0, 35.0], [80.0, 20.0]],
                index=["ERBB1", "ERK2", "AKT1", "STAT3"],
                columns=["SampleA", "SampleB"],
            )
            tsv_in = tmp_p / "tpm.tsv"
            tsv_out = tmp_p / "norm.tsv"
            df_in.to_csv(tsv_in, sep="\t")

            rc = cli_main([
                "normalize",
                "--tpm", str(tsv_in),
                "--reference-knots", str(knots_npz),
                "--out", str(tsv_out),
            ])
            self.assertEqual(rc, 0)
            out_df = pd.read_csv(tsv_out, sep="\t", index_col=0)
            self.assertEqual(list(out_df.index), ["EGFR", "MAPK1", "AKT1", "STAT3"])
            # Sample permutation invariance == 0.0
            norm_rev = normalize_tpm_matrix(df_in[["SampleB", "SampleA"]], reference_knots=knots_npz)
            self.assertAlmostEqual(
                float(np.max(np.abs(out_df["SampleA"].to_numpy() - norm_rev["SampleA"].to_numpy()))),
                0.0,
                places=5,
            )

    def test_ksea_and_inka_flexible_edges(self) -> None:
        sites = pd.DataFrame(
            {
                "S1": [2.5, 2.2, 2.4, 2.1, 2.3] + [0.0] * 10,
                "S2": [-1.8, -2.0, -1.9, -2.1, -1.7] + [0.1] * 10,
            },
            index=[f"EGFR:Y{1000+i}" for i in range(5)] + [f"BG:S{i}" for i in range(10)],
        )
        edges_dict = {
            "EGFR": [f"EGFR:Y{1000+i}" for i in range(5)],
            "UNCOV": ["EGFR:Y1000", "EGFR:Y1001"],
        }
        ksea = compute_ksea(sites, edges_dict, min_substrates=5)
        cov_s1 = ksea[(ksea["sample_id"] == "S1") & (ksea["kinase"] == "EGFR")].iloc[0]
        unc_s1 = ksea[(ksea["sample_id"] == "S1") & (ksea["kinase"] == "UNCOV")].iloc[0]
        self.assertTrue(bool(cov_s1["covered"]))
        self.assertGreater(float(cov_s1["ksea_z"]), 2.0)
        self.assertFalse(bool(unc_s1["covered"]))

        inka = compute_inka(
            sites,
            [("EGFR", f"EGFR:Y{1000+i}") for i in range(5)],
            {"EGFR": ["EGFR:Y1000"]},
            is_log2=True,
        )
        self.assertEqual(len(inka), 2)
        self.assertTrue(bool(inka.iloc[0]["covered"]))

    def test_ksea_and_inka_lowercase_map_and_duplicate_sites(self) -> None:
        sites_dup = pd.DataFrame(
            {
                "S1": [4.0, np.nan, 2.5, 2.4, 2.3, 2.2] + [0.0] * 10,
                "S2": [1.5, 2.5, 2.0, 2.1, 1.9, 2.2] + [0.1] * 10,
            },
            index=["EGFR:Y1000", "EGFR:Y1000"]
            + [f"EGFR:Y{1001+i}" for i in range(4)]
            + [f"BG:S{i}" for i in range(10)],
        )
        edges = [("EGFR", f"EGFR:Y{1000+i}") for i in range(5)]
        ksea = compute_ksea(sites_dup, edges, min_substrates=5)
        for sample_id in ("S1", "S2"):
            row = ksea[(ksea["sample_id"] == sample_id) & (ksea["kinase"] == "EGFR")].iloc[0]
            self.assertTrue(bool(row["covered"]), f"Duplicate site_id broke KSEA coverage for {sample_id}")
            self.assertEqual(int(row["n_substrates"]), 5)
            self.assertTrue(np.isfinite(float(row["ksea_z"])))
            self.assertGreater(float(row["ksea_z"]), 2.0)

        inka_lower = compute_inka(
            sites_dup,
            edges,
            {"egfr": ["EGFR:Y1000"]},
            min_substrates=5,
            is_log2=True,
        )
        inka_upper = compute_inka(
            sites_dup,
            edges,
            {"EGFR": ["EGFR:Y1000"]},
            min_substrates=5,
            is_log2=True,
        )
        self.assertEqual(len(inka_lower), 2)
        for sample_id in ("S1", "S2"):
            r_lo = inka_lower[inka_lower["sample_id"] == sample_id].iloc[0]
            r_hi = inka_upper[inka_upper["sample_id"] == sample_id].iloc[0]
            self.assertTrue(bool(r_lo["covered"]))
            self.assertTrue(np.isfinite(float(r_lo["inka_score"])))
            self.assertGreater(float(r_lo["inka_score"]), 0.0)
            self.assertAlmostEqual(float(r_lo["inka_score"]), float(r_hi["inka_score"]), places=6)

    def test_normalize_tpm_matrix_raises_on_zero_gene_overlap(self) -> None:
        df_disjoint = pd.DataFrame(
            [[50.0, 20.0], [10.0, 80.0]],
            index=["NONEXISTENT_GENE_A", "NONEXISTENT_GENE_B"],
            columns=["SampleA", "SampleB"],
        )
        with self.assertRaises(ValueError):
            normalize_tpm_matrix(
                df_disjoint,
                vocabulary=["EGFR", "MAPK1", "AKT1", "STAT3"],
                allow_synthetic_reference=True,
            )
        with tempfile.TemporaryDirectory() as tmp:
            knots_npz = Path(tmp) / "ref_knots.npz"
            np.savez(
                knots_npz,
                vocab=np.array(["EGFR", "MAPK1", "AKT1", "STAT3"], dtype=str),
                alias_keys=np.array([], dtype=str),
                alias_vals=np.array([], dtype=str),
                src_knots=np.linspace(0.0, 14.0, 15, dtype=np.float64),
                dst_knots=np.linspace(0.0, 12.0, 15, dtype=np.float64),
                fit_gene_mean=np.array([4.0, 5.0, 4.5, 5.5], dtype=np.float32),
                fit_gene_sd=np.array([1.2, 0.9, 1.0, 1.1], dtype=np.float32),
            )
            with self.assertRaises(ValueError):
                normalize_tpm_matrix(df_disjoint, reference_knots=knots_npz)

    def test_spatial_he_constants_and_dopri5_fallback_warning(self) -> None:
        tiles = np.full((2, 224, 224, 3), 180, dtype=np.uint8)
        norm_t = normalize_he_tiles_uint8(tiles)
        self.assertEqual(tuple(norm_t.shape), (2, 3, 224, 224))
        self.assertEqual(norm_t.dtype, torch.float32)

        with self.assertRaises(ValueError):
            integrate_conditional_flow_ode(lambda t, x: x, torch.zeros((2, 4, 1)), rtol=1e-2, atol=1e-2)

        real_import = builtins.__import__

        def _blocked_import(name, *args, **kwargs):
            if name in ("torchdiffeq", "zuko", "zuko.utils"):
                raise ImportError(f"Simulated missing {name}")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = _blocked_import
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                readout = sample_tile_conditional_expectation(
                    lambda t, x: -0.25 * x,
                    n_tiles=2,
                    n_genes=6,
                    mc_draws=3,
                    solver="dopri5",
                    n_steps=4,
                )
            self.assertEqual(readout.solver, "rk4_fallback_32step")
            self.assertEqual(readout.n_steps, 32)
            self.assertTrue(any(w.category is RuntimeWarning and "rk4_fallback_32step" in str(w.message) for w in caught))
        finally:
            builtins.__import__ = real_import

    def test_ppca_basis_deterministic_sign(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(20, 12)).astype(np.float32)
        b1 = fit_ppca_basis_from_training_tumors(x, rank=5)
        b2 = fit_ppca_basis_from_training_tumors(x, rank=5)
        self.assertEqual(float(np.max(np.abs(b1["components"] - b2["components"]))), 0.0)

    def test_cli_info_and_predict_subparser_registered(self) -> None:
        self.assertEqual(cli_main(["info"]), 0)
        bundle_p = resolve_bundle_path("/tmp/custom_bundle.pt")
        assets_p = resolve_assets_path(None, bundle_path=bundle_p)
        self.assertEqual(assets_p.name, "scp2000_inference_assets.npz")


    def test_notice_apache2_and_sole_copyright(self) -> None:
        notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Shuye Liu", notice)
        self.assertNotIn("commercial software", notice.lower())
        collapsed = re.sub(r"\s+", " ", notice)
        self.assertIsNone(
            re.search(
                r"All software[^.]*strictly for non-clinical academic research",
                collapsed,
                re.IGNORECASE,
            )
        )
        self.assertIn("commercial deployment of the", notice)
        self.assertIn("pretrained model weights or SCP2000 Atlas data", notice)

    def test_inference_strict_float32_no_bfloat16_autocast(self) -> None:
        inf_src = (REPO_ROOT / "src/scp2000/inference.py").read_text(encoding="utf-8")
        self.assertNotIn("torch.autocast", inf_src)
        self.assertNotIn("bfloat16", inf_src)
        manifest = load_model_manifest()
        self.assertEqual(manifest.get("precision"), "float32")

    def test_readme_and_forward_site_batch(self) -> None:
        from scp2000.architecture import (
            CurriculumConfig,
            DecoderReadout,
            SharedProgramDecoder,
            SiteFeatureBatch,
            forward_site_batch,
        )

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("forward_site_batch", readme)
        self.assertIn("forward_catalogue", readme)

        torch.manual_seed(7)
        cfg = CurriculumConfig(
            hidden_dim=128,
            attention_heads=4,
            program_dim=64,
            condition_dim=256,
            site_readout_mode="none",
        )
        model = SharedProgramDecoder(8, 10, 6, 4, 5, config=cfg, n_scored_sites=0)
        model.eval()
        batch = SiteFeatureBatch(
            local_site=torch.randn(3, 6, dtype=torch.float32),
            intra_site=torch.randn(3, 4, dtype=torch.float32),
            parent_ctx=torch.randn(1, 5, dtype=torch.float32),
            site_ids=torch.arange(3, dtype=torch.long),
        )
        rna = torch.randn(2, 8, dtype=torch.float32)
        sample_priors = torch.randn(2, 10, dtype=torch.float32)
        group_ids = torch.tensor([0, 1], dtype=torch.long)
        f0_scored = torch.randn(2, 3, dtype=torch.float32)
        delta_protein = torch.randn(2, 1, dtype=torch.float32)
        parent_ids = torch.zeros(3, dtype=torch.long)

        sig = inspect.signature(forward_site_batch)
        candidate_kwargs = {
            "rna": rna,
            "sample_priors": sample_priors,
            "priors": sample_priors,
            "group_ids": group_ids,
            "ref_rna": rna,
            "ref_priors": sample_priors,
            "ref_group_ids": group_ids,
            "F0_scored": f0_scored,
            "f0_scored": f0_scored,
            "F0": f0_scored,
            "f0": f0_scored,
            "delta_protein": delta_protein,
            "parent_ids": parent_ids,
            "scored_site_indices": torch.arange(3, dtype=torch.long),
        }
        call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        readout = forward_site_batch(model, batch, **call_kwargs)
        self.assertIsInstance(readout, DecoderReadout)
        self.assertTrue(hasattr(readout, "Y_total"))
        self.assertTrue(hasattr(readout, "F_parent"))
        self.assertTrue(hasattr(readout, "D_shared"))
        self.assertIsNotNone(readout.F_parent)
        self.assertIsNotNone(readout.D_shared)
        self.assertEqual(readout.Y_total.dtype, torch.float32)
        self.assertEqual(tuple(readout.Y_total.shape), tuple(readout.F_parent.shape))
        self.assertEqual(tuple(readout.Y_total.shape), tuple(readout.D_shared.shape))
        self.assertTrue(torch.allclose(readout.Y_total, readout.F_parent + readout.D_shared, atol=1e-5))

    def test_curriculum_dynamic_matches_yhat_with_comp_gamma(self) -> None:
        from shared_program.curriculum import BatchedSharedProgram, CurriculumConfig, ParentBucketPack

        torch.manual_seed(0)
        cfg = CurriculumConfig(
            hidden_dim=128,
            attention_heads=4,
            program_dim=64,
            condition_dim=256,
            site_readout_mode="none",
        )
        model = BatchedSharedProgram(8, 10, 6, 4, 5, config=cfg, n_scored_sites=0)
        model.comp_gamma_dsh = torch.tensor(0.35, dtype=torch.float32)
        model.comp_gamma_3c = torch.tensor(0.65, dtype=torch.float32)
        model.eval()
        pack = ParentBucketPack(torch.tensor([0, 0, 1, 1], dtype=torch.long))
        out = model.forward_catalogue(
            rna=torch.randn(2, 8),
            sample_priors=torch.randn(2, 10),
            group_ids=torch.tensor([0, 1], dtype=torch.long),
            ref_rna=torch.randn(2, 8),
            ref_priors=torch.randn(2, 10),
            ref_group_ids=torch.tensor([0, 1], dtype=torch.long),
            local_site_feat=torch.randn(4, 6),
            intra_site_feat=torch.randn(4, 4),
            parent_ctx_feat=torch.randn(2, 5),
            pack=pack,
            scored_site_indices=torch.arange(4, dtype=torch.long),
            F0_scored=torch.randn(2, 4),
            delta_protein=torch.randn(2, 2),
        )
        self.assertTrue(torch.allclose(out.yhat, out.Fnew + out.D, atol=1e-6))

    def test_p0_8_security_and_mask_fixes(self) -> None:
        import hashlib
        from shared_program import access, audit, functional_launch, phase24_sc_drug_and_rtk
        from shared_program.sealing import SealContractError

        # audit._load_original_guard enforces SHA-256 when non-empty
        audit_sha = hashlib.sha256(audit._resolve_default_guard_path().read_bytes()).hexdigest()
        guard = audit._load_original_guard(audit_sha)
        self.assertIsNone(guard(["/tmp/ok_file.tsv"], ["SAMPLE_1"]))
        with self.assertRaises(PermissionError):
            guard(["/tmp/VAL_793/data.tsv"])
        with self.assertRaises(PermissionError):
            guard(["/tmp/ok.tsv"], ["PXD068672_s1"])
        with self.assertRaises(ValueError):
            audit._load_original_guard("0" * 64)
        with self.assertRaises(ValueError):
            audit._load_original_guard("not-a-sha")

        # access.TrainingAccess._authorize enforces role validation
        fake = object.__new__(access.TrainingAccess)
        fake._guard = guard
        fake._initial_guard = guard
        fake._roots = (Path("/tmp").resolve(),)
        fake._sealed_roots = ()
        fake._protected = ()
        fake._entities = {
            "fit_item": {"path": "/tmp/fit.npz", "role": "FIT"},
            "dev_item": {"path": "/tmp/dev.npz", "role": "DEV"},
        }
        item, _ = fake._authorize("fit_item", "FIT")
        self.assertEqual(item["role"], "FIT")
        with self.assertRaises(SealContractError):
            fake._authorize("fit_item", "HOLD")
        with self.assertRaises(SealContractError):
            fake._authorize("dev_item", "FIT")

        # functional_launch._RemoteContentHashTransport enforces guards
        tr_empty = functional_launch._RemoteContentHashTransport({})
        with self.assertRaises(NotImplementedError):
            tr_empty.require_declared("/tmp/foo.txt")
        tr = functional_launch._RemoteContentHashTransport({"root": {"path": "/tmp/ws"}})
        with self.assertRaises(PermissionError):
            tr.require_declared("/tmp/ws/VAL_793/secret.pt")
        with self.assertRaises(SealContractError):
            tr.require_declared("/etc/passwd")
        tr.require_declared("/tmp/ws/data/ok.tsv")

        # functional.py train_bridge must not read held-out s1_mask in null-space constraints
        func_src = (REPO_ROOT / "src/shared_program/functional.py").read_text(encoding="utf-8")
        self.assertIn("fit_ctx_b = np.isin(assay.context, assay.fit_sites)", func_src)
        self.assertNotIn("s1_ctx_b = ids(assay.data.s1_mask)[assay.context]", func_src)

        # phase24 canonical enzyme index builder (legacy typo alias removed)
        self.assertTrue(callable(phase24_sc_drug_and_rtk.build_official_hgnc_to_enzyme_index))
        legacy_typo = "build_official_hgnc_to_enzym" + "kdir_index"
        self.assertFalse(hasattr(phase24_sc_drug_and_rtk, legacy_typo))

    def test_predict_from_tpm_and_cli_smoke_with_calibration(self) -> None:
        from scp2000.architecture import CurriculumConfig, SharedProgramDecoder
        from scp2000.bundle import BundleVerificationError, compute_sha256

        torch.manual_seed(123)
        n_genes, n_parents, n_sites, n_enz = 6, 2, 3, 2
        vocab = np.array(["EGFR", "EGF", "PRKACA", "MAPK1", "AKT1", "STAT3"], dtype=str)
        # Build minimal priors dim for split_prior_norm=True (pathway_head_dim=305):
        # holo(1: PKA) + lr(1: EGFR-EGF) + tf(305) + corum(2) + dp_proj(2) = 311
        prior_dim = 311
        cfg = CurriculumConfig(
            hidden_dim=128,
            attention_heads=4,
            program_dim=64,
            condition_dim=256,
            split_prior_norm=True,
            site_readout_mode="none",
        )
        model = SharedProgramDecoder(n_genes, prior_dim, 6, 4, 5, config=cfg, n_scored_sites=0)
        model.eval()
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        h_dim = cfg.hidden_dim
        p_dim = cfg.program_dim
        c_dim = cfg.condition_dim
        seed_entry = {
            "config_dict": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
            "model_state_dict": sd,
            "proj_state": {
                "e_mu": np.zeros((c_dim,), dtype=np.float32),
                "ve_proj": np.eye(c_dim, 32, dtype=np.float32),
                "r_mu": np.zeros((h_dim,), dtype=np.float32),
                "vr_proj": np.eye(h_dim, 16, dtype=np.float32),
                "h_mu": np.zeros((p_dim + 32 + 16,), dtype=np.float32),
                "h_sd": np.ones((p_dim + 32 + 16,), dtype=np.float32),
                "g_means": np.zeros((1, p_dim + 32 + 16), dtype=np.float32),
                "g_has": np.zeros((1,), dtype=bool),
            },
            "enzyme_bypass": {
                "enz_rna_cols": np.array([0, 1], dtype=np.int64),
                "w_enz_hidden": np.zeros((n_enz, p_dim + 32 + 16), dtype=np.float32),
                "w_enz_self_rna": np.ones((n_enz,), dtype=np.float32),
            },
            "delta_w": np.full((n_sites, p_dim + 32 + 16), 0.05, dtype=np.float32),
            "gate_vec": np.ones((n_sites,), dtype=np.float32),
            "gamma_nn_dsh": 1.0,
            "gamma_nn_dw": 0.5,
            "alpha_ext_fit_loso": 0.5,
            "alpha_dw_ext_for_d": 0.5,
            "site_ext_gate": np.array([0.8, 0.5, 0.2], dtype=np.float32),
            "ood_state": {
                "enabled": True,
                "mode": "centered_nn3_v2",
                "c_st_norm": np.array(
                    [[0.25, 0.96824584], [0.25, 0.96824584], [0.25, 0.96824584]],
                    dtype=np.float32,
                ),
                "top_cols": np.array([0, 1], dtype=np.int64),
                "act_thr": 0.0,
                "idf_vec": np.ones((2,), dtype=np.float32),
                "tau_lo": 0.1,
                "tau_hi": 0.5,
                "fit_f0_within_sd": 0.20493,
                "f0_var_cap": 2.96573,
            },
        }
        bundle = {
            "seeds": [seed_entry],
            "kinase_names": ["EGFR", "MAPK1"],
            "alpha_ext_fit_loso": 0.5,
            "alpha_dw_ext_for_d": 0.5,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            b_path = tmp_p / "mini_bundle.pt"
            a_path = tmp_p / "scp2000_inference_assets.npz"
            torch.save(bundle, b_path)
            np.savez(
                a_path,
                vocab=vocab,
                alias_keys=np.array([], dtype=str),
                alias_vals=np.array([], dtype=str),
                src_knots=np.linspace(0.0, 14.0, 15, dtype=np.float64),
                dst_knots=np.linspace(0.0, 12.0, 15, dtype=np.float64),
                fit_gene_mean=np.full((n_genes,), 4.0, dtype=np.float32),
                fit_gene_sd=np.ones((n_genes,), dtype=np.float32),
                pt_n_parents=np.array(n_parents, dtype=np.int64),
                pt_n_vocab=np.array(n_genes, dtype=np.int64),
                pt_avail=np.ones((n_parents,), dtype=bool),
                pt_v_ok_idx=np.arange(n_genes, dtype=np.int64),
                pt_v_src_ok=np.arange(n_genes, dtype=np.int64),
                pt_v_sc_ok=np.ones((n_genes,), dtype=np.float32),
                pt_v_mn_ok=np.zeros((n_genes,), dtype=np.float32),
                pt_imp_mean=np.zeros((n_genes,), dtype=np.float32),
                pt_rna_mu=np.zeros((n_genes,), dtype=np.float32),
                pt_rna_sc=np.ones((n_genes,), dtype=np.float32),
                pt_W_data=np.array([0.1, 0.2], dtype=np.float32),
                pt_W_indices=np.array([0, 1], dtype=np.int32),
                pt_W_indptr=np.array([0, 1, 2], dtype=np.int32),
                pt_A_glob=np.zeros((n_genes, 1), dtype=np.float32),
                pt_B_glob=np.zeros((1, n_parents), dtype=np.float32),
                pt_b_tot=np.zeros((n_parents,), dtype=np.float32),
                F_mean=np.zeros((n_sites,), dtype=np.float32),
                F_beta=np.ones((n_sites,), dtype=np.float32),
                site_parent_index=np.array([0, 0, 1], dtype=np.int64),
                dp_global=np.zeros((n_parents,), dtype=np.float32),
                corum_offsets=np.array([0, 2], dtype=np.int32),
                corum_cols=np.array([0, 1], dtype=np.int32),
                corum_has_copy=np.array([0], dtype=np.uint8),
                corum_copy_offsets=np.array([0, 0], dtype=np.int32),
                corum_copy_vals=np.array([], dtype=np.float32),
                corum_gene_mean=np.zeros((n_genes,), dtype=np.float32),
                corum_gene_scale=np.ones((n_genes,), dtype=np.float32),
                tf_W=np.zeros((n_genes, 305), dtype=np.float32),
                v_dp=np.eye(n_parents, 2, dtype=np.float32),
                pw_mu=np.zeros((307,), dtype=np.float32),
                pw_sd=np.ones((307,), dtype=np.float32),
                co_mu=np.zeros((2,), dtype=np.float32),
                co_sd=np.ones((2,), dtype=np.float32),
                dp_mu=np.zeros((2,), dtype=np.float32),
                dp_sd=np.ones((2,), dtype=np.float32),
                enzyme_names_422=np.array(["EGFR", "MAPK1"], dtype=str),
                cond_parent_ids=np.array([0, 0, 1], dtype=np.int64),
                cond_geometry_pairs=np.zeros((0, 2), dtype=np.int64),
                cond_geometry_distances=np.zeros((0,), dtype=np.float32),
                cond_pos=np.array([0, 1, 2], dtype=np.int64),
                sc_idx=np.array([0, 1, 2], dtype=np.int64),
                scored_pids=np.array([0, 0, 1], dtype=np.int64),
                scored_site_keys=np.array(["P00533:Y1068", "P00533:S1046", "P28482:T185"], dtype=str),
                scored_gene_sites=np.array(["EGFR:Y1068", "EGFR:S1046", "MAPK1:T185"], dtype=str),
                scored_tiers=np.array(["S0", "S0", "S1"], dtype=str),
                psp_edge_kinases=np.array(["EGFR"], dtype=str),
                psp_edge_sites=np.array(["EGFR:Y1068"], dtype=str),
                psp_edge_uniprot_sites=np.array(["P00533:Y1068"], dtype=str),
                seed0_global_h_anchor=np.zeros((1, c_dim), dtype=np.float32),
                seed0_global_w_anchor=np.zeros((1, c_dim), dtype=np.float32),
                seed0_lin_ref_mean=np.zeros((1, h_dim), dtype=np.float32),
                seed0_static_sc=np.ones((n_sites, p_dim), dtype=np.float32) * 0.1,
                seed0_alpha_sc=np.zeros((n_sites,), dtype=np.float32),
                seed0_beta_p_sc=np.array([], dtype=np.float32),
                seed0_res_site_sc=np.zeros((n_sites, h_dim), dtype=np.float32),
                seed0_shallow_c=np.zeros((n_sites, h_dim), dtype=np.float32),
                seed0_base_cond_sc=np.zeros((n_sites, p_dim), dtype=np.float32),
            )
            b_sha = compute_sha256(b_path)
            a_sha = compute_sha256(a_path)
            repo_manifest = load_model_manifest()
            repo_assets_sha = str((repo_manifest.get("inference_assets") or {}).get("sha256") or "").strip().lower()
            self.assertRegex(repo_assets_sha, r"^[0-9a-f]{64}$")

            df_tpm = pd.DataFrame(
                [[500.0, 0.0], [0.0, 0.0], [10.0, 200.0], [10.0, 200.0], [10.0, 50.0], [10.0, 50.0]],
                index=vocab,
                columns=["S1", "S2"],
            )
            with self.assertRaises(BundleVerificationError):
                predict_from_tpm(
                    df_tpm,
                    bundle_path=b_path,
                    assets_path=a_path,
                    expected_sha256=b_sha,
                    expected_assets_sha256="f" * 64,
                    verify_checksum=True,
                )

            manifest_ok = tmp_p / "model_manifest_ok.json"
            manifest_bad = tmp_p / "model_manifest_bad.json"
            manifest_ok.write_text(json.dumps({"inference_assets": {"sha256": a_sha}}), encoding="utf-8")
            manifest_bad.write_text(json.dumps({"inference_assets": {"sha256": "e" * 64}}), encoding="utf-8")
            old_manifest_env = os.environ.get("SCP2000_MANIFEST_PATH")
            old_assets_sha_env = os.environ.pop("SCP2000_ASSETS_SHA256", None)
            try:
                os.environ["SCP2000_MANIFEST_PATH"] = str(manifest_bad)
                with self.assertRaises(BundleVerificationError):
                    predict_from_tpm(
                        df_tpm,
                        bundle_path=b_path,
                        assets_path=a_path,
                        expected_sha256=b_sha,
                        verify_checksum=True,
                    )

                os.environ["SCP2000_MANIFEST_PATH"] = str(manifest_ok)
                out = predict_from_tpm(
                    df_tpm,
                    bundle_path=b_path,
                    assets_path=a_path,
                    expected_sha256=b_sha,
                    verify_checksum=True,
                )
                self.assertEqual(out.audit["precision"], "float32")
                self.assertIn(out.audit["bundle_sha256_verified"], (True, b_sha))
                self.assertIn(out.audit["assets_sha256_verified"], (True, a_sha))
                self.assertTrue(bool(out.audit["assets_sha256_verified"]))
                self.assertTrue(out.audit["site_ext_gate_applied"])
                self.assertIs(out.audit["ood_gate_applied"], True)
                self.assertLess(float(out.audit["ood_gate_mean"]), 0.9999)
                np.testing.assert_allclose(
                    out.sites.to_numpy(dtype=np.float32),
                    out.f_parent.to_numpy(dtype=np.float32) + out.d_dynamic.to_numpy(dtype=np.float32),
                    atol=1e-6,
                )

                out_s1 = predict_from_tpm(
                    df_tpm[["S1"]],
                    bundle_path=b_path,
                    assets_path=a_path,
                    expected_sha256=b_sha,
                    verify_checksum=True,
                )
                out_s2 = predict_from_tpm(
                    df_tpm[["S2"]],
                    bundle_path=b_path,
                    assets_path=a_path,
                    expected_sha256=b_sha,
                    verify_checksum=True,
                )
                self.assertIs(out_s1.audit["ood_gate_applied"], True)
                self.assertLess(float(out_s1.audit["ood_gate_mean"]), 0.9999)
                self.assertIs(out_s2.audit["ood_gate_applied"], True)
                self.assertLess(float(out_s2.audit["ood_gate_mean"]), 0.9999)
                np.testing.assert_allclose(
                    out_s1.sites["S1"].to_numpy(dtype=np.float32),
                    out.sites["S1"].to_numpy(dtype=np.float32),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    out_s2.sites["S2"].to_numpy(dtype=np.float32),
                    out.sites["S2"].to_numpy(dtype=np.float32),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    out_s1.f_parent["S1"].to_numpy(dtype=np.float32),
                    out.f_parent["S1"].to_numpy(dtype=np.float32),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    out_s1.d_dynamic["S1"].to_numpy(dtype=np.float32),
                    out.d_dynamic["S1"].to_numpy(dtype=np.float32),
                    atol=1e-5,
                )

                tpm_tsv = tmp_p / "tpm.tsv"
                out_dir = tmp_p / "out_cli"
                df_tpm.to_csv(tpm_tsv, sep="\t")
                rc = cli_main([
                    "predict",
                    "--tpm", str(tpm_tsv),
                    "--bundle", str(b_path),
                    "--assets", str(a_path),
                    "--sha256", b_sha,
                    "--out-dir", str(out_dir),
                ])
                self.assertEqual(rc, 0)
                self.assertTrue((out_dir / "predicted_sites_Y.tsv").is_file())
                ksea_cli_out = out_dir / "standalone_ksea.tsv"
                rc_ksea = cli_main([
                    "ksea",
                    "--sites", str(out_dir / "predicted_sites_Y.tsv"),
                    "--assets", str(a_path),
                    "--min-substrates", "1",
                    "--out", str(ksea_cli_out),
                ])
                self.assertEqual(rc_ksea, 0)
                self.assertTrue(ksea_cli_out.is_file())
            finally:
                if old_manifest_env is not None:
                    os.environ["SCP2000_MANIFEST_PATH"] = old_manifest_env
                else:
                    os.environ.pop("SCP2000_MANIFEST_PATH", None)
                if old_assets_sha_env is not None:
                    os.environ["SCP2000_ASSETS_SHA256"] = old_assets_sha_env


class TestForwardSiteBatchContract(unittest.TestCase):
    def test_model_forward_site_batch_and_esm2_slicing(self) -> None:
        from types import SimpleNamespace
        from scp2000.architecture import (
            BatchedSharedProgram,
            CurriculumConfig,
            DecoderReadout,
            SCP2000Model,
            SiteFeatureBatch,
            forward_site_batch,
        )

        torch.manual_seed(17)
        cfg = CurriculumConfig(
            program_dim=64,
            condition_dim=256,
            hidden_dim=16,
            attention_heads=2,
            esm2_layer="L22",
        )
        # 501 non-ESM local + 1280 ESM = 1781 total local_site_dim
        non_esm_local_dim = 501
        esm_dim = 1280
        local_dim = non_esm_local_dim + esm_dim
        non_esm_intra_dim = 12
        intra_dim = non_esm_intra_dim + esm_dim
        parent_dim = 10

        for cls in (SCP2000Model, BatchedSharedProgram):
            model = cls(
                rna_dim=16,
                sample_prior_dim=8,
                local_site_dim=local_dim,
                intra_site_dim=intra_dim,
                parent_ctx_dim=parent_dim,
                config=cfg,
            )
            model.eval()
            local_site = torch.randn(4, local_dim)
            intra_site = torch.randn(4, intra_dim)
            parent_ctx = torch.randn(2, parent_dim)
            parent_ids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
            esm2_mid_z = torch.randn(4, esm_dim)
            u_state = torch.randn(3, cfg.program_dim)

            batch = SiteFeatureBatch(
                local_site=local_site,
                intra_site=intra_site,
                parent_ctx=parent_ctx,
                parent_ids=parent_ids,
                esm2_mid_z=esm2_mid_z,
            )
            batch_explicit = SiteFeatureBatch(
                local_site=local_site,
                intra_site=intra_site,
                parent_ctx=parent_ctx,
                parent_ids=parent_ids,
                esm2_mid_z=esm2_mid_z,
                non_esm_local=local_site[:, :non_esm_local_dim],
            )
            with torch.no_grad():
                ro_method = model.forward_site_batch(batch, u_state=u_state)
                ro_fn = forward_site_batch(model, batch, u_state=u_state)
                ro_explicit = forward_site_batch(model, batch_explicit, u_state=u_state)
            self.assertIsInstance(ro_method, DecoderReadout)
            self.assertEqual(tuple(ro_method.Y_total.shape), (3, 4))
            self.assertEqual(tuple(ro_method.F_parent.shape), (3, 4))
            self.assertEqual(tuple(ro_method.D_dynamic.shape), (3, 4))
            torch.testing.assert_close(ro_method.Y_total, ro_fn.Y_total)
            torch.testing.assert_close(ro_method.D_dynamic, ro_fn.D_dynamic)
            torch.testing.assert_close(ro_fn.Y_total, ro_explicit.Y_total)
            torch.testing.assert_close(ro_fn.D_dynamic, ro_explicit.D_dynamic)

            if cls is BatchedSharedProgram:
                legacy_batch = SimpleNamespace(
                    local_site=local_site,
                    intra_site=intra_site,
                    parent_ctx=parent_ctx,
                )
                with torch.no_grad():
                    ro_legacy = model.forward_site_batch(
                        legacy_batch,
                        u_state=u_state,
                        parent_ids=parent_ids,
                        esm2_mid_z=esm2_mid_z,
                        non_esm_local_feat=local_site[:, :non_esm_local_dim],
                        non_esm_intra_feat=intra_site[:, :non_esm_intra_dim],
                    )
                self.assertIsInstance(ro_legacy, DecoderReadout)
                torch.testing.assert_close(ro_legacy.Y_total, ro_explicit.Y_total)
                torch.testing.assert_close(ro_legacy.D_dynamic, ro_explicit.D_dynamic)



class TestReleasePolishFixes(unittest.TestCase):
    def test_module_entrypoint_python_m_scp2000(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        res = subprocess.run(
            [sys.executable, "-m", "scp2000", "info"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        payload = json.loads(res.stdout)
        self.assertEqual(payload.get("precision"), "float32")

    def test_legacy_frozen_v2_release_bundle_fallback(self) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        from analyses._shared import paths as scp_paths

        old_b = os.environ.pop("SCP2000_BUNDLE_PATH", None)
        old_d = os.environ.pop("SCP2000_DATA_ROOT", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                wdir = root / "weights"
                wdir.mkdir(parents=True)
                legacy_pt = wdir / "FROZEN_V2_RELEASE_BUNDLE.pt"
                legacy_pt.write_bytes(b"stub")
                self.assertEqual(resolve_bundle_path(None, root=root), legacy_pt)
                self.assertEqual(scp_paths.get_bundle_path(repo_root=root, env={}), legacy_pt)
                canon_pt = wdir / "scp2000_frozen_ensemble.pt"
                canon_pt.write_bytes(b"canon")
                self.assertEqual(resolve_bundle_path(None, root=root), canon_pt)
                self.assertEqual(scp_paths.get_bundle_path(repo_root=root, env={}), canon_pt)
        finally:
            if old_b is not None:
                os.environ["SCP2000_BUNDLE_PATH"] = old_b
            if old_d is not None:
                os.environ["SCP2000_DATA_ROOT"] = old_d

    def test_metadata_five_authors_sole_software_copyright_and_openslide(self) -> None:
        notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        lic_data = (REPO_ROOT / "LICENSE-DATA").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        env_yml = (REPO_ROOT / "environment.yml").read_text(encoding="utf-8")

        self.assertIn("Software Copyright (c) 2026 Shuye Liu.", notice)
        self.assertIn("belong solely and exclusively to Shuye Liu", notice)
        for author in ("Shuye Liu", "Shentao Wang", "Guan Wang", "Zheming Liu", "Ke Gong"):
            self.assertIn(author, notice)
            self.assertIn(author, lic_data)
            self.assertIn(author, readme)
        self.assertNotIn("Shuye Liu and Ke Gong", lic_data)
        self.assertIn("Hubei Province Key Laboratory of Allergy and Immunology", readme)
        self.assertIn("\n  - openslide\n", env_yml)

    def test_render_xenium_has_no_internal_server_paths(self) -> None:
        xen_src = (REPO_ROOT / "figures/_lib/render_xenium.py").read_text(encoding="utf-8")
        for forbidden in ("experiments/expert_runs", "exp_v2_20261214", "01_data/01_raw", "flt4_visium_spatial_20261213"):
            self.assertNotIn(forbidden, xen_src)

if __name__ == "__main__":
    unittest.main()
