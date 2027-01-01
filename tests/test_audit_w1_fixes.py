"""Regression tests for Wave 2 W1 code audit fixes."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import typing
import unittest

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scp2000.inference import _safe_torch_load, inspect_frozen_ensemble_bundle, load_frozen_ensemble
from scp2000.ksea import compute_inka, compute_ksea
from shared_program import inventory
from shared_program.jive_stoich import ComplexBufferingProteinHead
from shared_program.nat_rna import _frozen_quantile_class


class _EvilPayload:
    def __reduce__(self):
        return (os.system, ("echo SHOULD_NEVER_RUN",))


class TestAuditW1Fixes(unittest.TestCase):
    def test_ksea_inka_type_hints_and_linear_default(self) -> None:
        self.assertIn("return", typing.get_type_hints(compute_ksea))
        self.assertIn("is_log2", typing.get_type_hints(compute_inka))

        sites_lin = pd.DataFrame(
            {"S1": [4.0, 4.0, 4.0, 4.0, 9.0]},
            index=[f"K:S{i}" for i in range(4)] + ["K:S4"],
        )
        edges = [("K", f"K:S{i}") for i in range(5)]
        res = compute_inka(sites_lin, edges, {"K": ["K:S4"]}, min_substrates=5)
        self.assertTrue(bool(res.iloc[0]["covered"]))
        # sub_sum = 4+4+4+4+9 = 25, kin_sum = 9 -> sqrt(225) = 15.0
        self.assertAlmostEqual(float(res.iloc[0]["inka_score"]), 15.0, places=6)

        sites_neg = sites_lin.copy()
        sites_neg.iloc[0, 0] = -1.0
        with self.assertRaises(ValueError):
            compute_inka(sites_neg, edges, {"K": ["K:S4"]}, min_substrates=5)

    def test_safe_torch_load_and_sha256_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok_pt = Path(tmp) / "ok.pt"
            payload = {
                "tensor": torch.arange(4, dtype=torch.float32),
                "arr": np.array([1.0, 2.0], dtype=np.float32),
                "scalar": np.float32(3.5),
            }
            torch.save(payload, ok_pt)
            loaded = _safe_torch_load(ok_pt)
            self.assertTrue(torch.equal(loaded["tensor"], payload["tensor"]))
            np.testing.assert_array_equal(loaded["arr"], payload["arr"])

            evil_pt = Path(tmp) / "evil.pt"
            torch.save({"bad": _EvilPayload()}, evil_pt)
            with self.assertRaises((pickle.UnpicklingError, RuntimeError, ValueError)):
                _safe_torch_load(evil_pt)

            # Passing expected_sha256=None or "" must NOT bypass checksum check when verify_checksum=True
            with self.assertRaises(ValueError):
                inspect_frozen_ensemble_bundle(ok_pt, expected_sha256=None, verify_checksum=True)
            with self.assertRaises(ValueError):
                load_frozen_ensemble(ok_pt, expected_sha256="", verify_checksum=True)

    def test_nat_rna_frozen_calibration_sha_matches(self) -> None:
        cls, schema = _frozen_quantile_class()
        self.assertTrue(callable(cls))
        self.assertTrue(str(schema))

    def test_inventory_package_pattern_not_match_all(self) -> None:
        self.assertIsNotNone(inventory.PACKAGE_PATTERN.search("src/shared_program/foo.py"))
        self.assertIsNotNone(inventory.PACKAGE_PATTERN.search("scp2000_v2_release"))
        self.assertIsNotNone(inventory.PACKAGE_PATTERN.search("human_program_bundle"))
        self.assertIsNone(inventory.PACKAGE_PATTERN.search("unrelated_file.txt"))
        self.assertIsNone(inventory.PACKAGE_PATTERN.search("README.md"))
        self.assertIsNone(inventory.PACKAGE_PATTERN.search("sample_001"))

    def test_prep_cmap_c_agg_argc_and_mtx_header(self) -> None:
        src_py = (REPO_ROOT / "analyses/_shared/prep_cmap_sciplex_tahoe_20261129.py").read_text(encoding="utf-8")
        tree = ast.parse(src_py)
        c_src = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "C_AGG_SRC" for t in node.targets):
                c_src = ast.literal_eval(node.value)
                break
        self.assertIsNotNone(c_src)
        self.assertIn("if (argc < 6) return 1;", c_src)
        self.assertIn("skipped_header", c_src)
        self.assertNotIn('["bash", "-c"', src_py)

        if shutil.which("gcc"):
            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                c_p = tp / "agg.c"
                b_p = tp / "agg"
                g_p = tp / "c2g.bin"
                o_p = tp / "out.bin"
                c_p.write_text(c_src, encoding="utf-8")
                subprocess.check_call(["gcc", "-O2", str(c_p), "-o", str(b_p)])
                # Fewer than 6 args must fail cleanly with return code 1
                rc_bad = subprocess.call([str(b_p), str(g_p), "2", "3", "2"])
                self.assertEqual(rc_bad, 1)
                # MatrixMarket input with comments + dimensions line (2 genes, 2 cells, 2 nnz)
                np.array([0, 1], dtype=np.int32).tofile(g_p)
                mtx = (
                    "%%MatrixMarket matrix coordinate integer general\n"
                    "% synthetic comment\n"
                    "2 2 2\n"
                    "1 1 5\n"
                    "2 2 7\n"
                )
                subprocess.run(
                    [str(b_p), str(g_p), "2", "2", "2", str(o_p)],
                    input=mtx,
                    text=True,
                    check=True,
                    stderr=subprocess.DEVNULL,
                )
                out = np.fromfile(o_p, dtype=np.float32).reshape(2, 2)
                expected = np.array([[5.0, 0.0], [0.0, 7.0]], dtype=np.float32)
                np.testing.assert_allclose(out, expected)

    def test_jive_stoich_emb_mean_saved_and_legacy_strict_load(self) -> None:
        torch.manual_seed(0)
        head = ComplexBufferingProteinHead(rna_dim=6, n_parents=4, condition_dim=8, rank=3)
        self.assertIn("emb_mean", head.state_dict())

        # Fit with strongly shifted embeddings to verify centering mean is saved and applied
        n = 18
        emb = torch.randn(n, 8) + 3.5
        rna = torch.randn(n, 6)
        gids = torch.zeros(n, dtype=torch.long)
        prot_res = torch.randn(n, 4)
        prot_mask = torch.ones(n, 4, dtype=torch.bool)
        studies = np.array(["ST1"] * 9 + ["ST2"] * 9)
        head.fit_closed_form(emb, rna, gids, prot_res, prot_mask, studies, min_prot_obs=2)
        self.assertGreater(float(head.emb_mean.abs().max().item()), 1.0)

        # B=1 vs B=N exact invariance
        y_all = head(emb[:4], rna[:4], gids[:4])
        y_one = torch.cat([head(emb[i : i + 1], rna[i : i + 1], gids[i : i + 1]) for i in range(4)], dim=0)
        self.assertLess(float((y_all - y_one).abs().max().item()), 1e-5)

        # Legacy checkpoint without emb_mean still loads under strict=True
        sd_legacy = {k: v.clone() for k, v in head.state_dict().items() if k != "emb_mean"}
        head2 = ComplexBufferingProteinHead(rna_dim=6, n_parents=4, condition_dim=8, rank=3)
        head2.load_state_dict(sd_legacy, strict=True)
        self.assertEqual(float(head2.emb_mean.abs().max().item()), 0.0)

    def test_eval_kvec_order_and_unique_s0_labels(self) -> None:
        src = (REPO_ROOT / "src/shared_program/scripts/run_v2_final_release_eval.py").read_text(encoding="utf-8")
        idx_assign = src.index("kvec_np = encode_universal_signor_drug_vector")
        idx_use = src.index("if not t_enz and float(kvec_np.max()) > 0.0:")
        self.assertLess(idx_assign, idx_use)
        for lbl in (
            "S0_uncentered_site_pearson",
            "S0_uncentered_site_cosine",
            "S0_uncentered_patient_pearson",
            "S0_uncentered_patient_cosine",
        ):
            self.assertIn(lbl, src)
        self.assertNotIn('and "" in bm', src)

    def test_phase5_missing_ckpt_guard_and_optional_export(self) -> None:
        src = (REPO_ROOT / "analyses/_shared/denovo_variant/run_phase5_ag2_cis_adapter.py").read_text(encoding="utf-8")
        self.assertIn("raise FileNotFoundError(", src)
        self.assertIn("export_candAB_for_ai2_available", src)

    def test_virtues_tsv_not_used_as_directory(self) -> None:
        vm = (REPO_ROOT / "analyses/_shared/run_virtues_masking_completion.py").read_text(encoding="utf-8")
        vp = (REPO_ROOT / "analyses/_shared/run_virtues_ppca_expA_and_fastB2.py").read_text(encoding="utf-8")
        self.assertNotIn('cohort_materials_metadata.tsv"', vm)
        self.assertNotIn('cohort_materials_metadata.tsv"', vp)


if __name__ == "__main__":
    unittest.main()