"""Check that public expression, calibration and site-scoring interfaces agree."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scp2000 import (
    compute_inka,
    compute_ksea,
    load_reference_assets,
    normalize_tpm_array,
    normalize_tpm_matrix,
    predict_from_tpm,
)
from scp2000.inference import _map_input_df_to_fit_z


class ExpressionContracts(unittest.TestCase):
    def setUp(self):
        # A reference name may also be an alias for another gene in a later release.
        self.assets = {
            "vocab": np.array(["A", "B", "C"]),
            "alias_keys": np.array(["A", "B", "OLD_C"]),
            "alias_vals": np.array(["ABSENT", "C", "C"]),
            "fit_gene_mean": np.array([1, 3, 7], dtype=np.float32),
            "fit_gene_sd": np.array([2, 1, 4], dtype=np.float32),
            "src_knots": np.array([0., 10.]),
            "dst_knots": np.array([0., 10.]),
        }
        self.matrix = pd.DataFrame({"one": [3, 15, 31], "two": [7, 1, 127]}, index=["a", "B", "old_c"])

    def test_exact_names_precede_aliases_in_both_interfaces(self):
        z = normalize_tpm_matrix(self.matrix, reference_knots=self.assets)
        np.testing.assert_array_equal(z, [[0.5, 1], [1, -2], [-0.5, 0]])
        for frame, kind in ((self.matrix, "tpm"), (z, "fit_z")):
            actual, audit = _map_input_df_to_fit_z(frame, self.assets, input_kind=kind)
            np.testing.assert_array_equal(actual, z.values.T)
            self.assertEqual(audit["genes_matched"], 3)

    def test_vocabulary_subset_and_reordering_keep_gene_specific_moments(self):
        full = normalize_tpm_matrix(self.matrix, reference_knots=self.assets)
        for subset in (["C", "B", "A"], ["B", "A"], ["C"]):
            actual = normalize_tpm_matrix(self.matrix, vocabulary=subset, reference_knots=self.assets)
            pd.testing.assert_frame_equal(actual, full.loc[subset])

    def test_missing_or_ambiguous_moments_raise(self):
        for changes in ({"fit_gene_mean": None}, {"fit_gene_mean": [0]},
                        {"fit_gene_sd": [1, np.nan, 1]}, {"vocab": ["A", "a", "B"]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                normalize_tpm_matrix(self.matrix, reference_knots={**self.assets, **changes})
        with self.assertRaises(ValueError):
            normalize_tpm_matrix(self.matrix, reference_knots=self.assets, vocabulary=["A", "Z"])

    def test_normalized_rank_reference_can_be_reused(self):
        ref = load_reference_assets([0., 4.])
        self.assertEqual(load_reference_assets(ref)["mode"], "rank_quantile")
        out = normalize_tpm_matrix(self.matrix, reference_knots=ref, output_scale="reference_quantile")
        np.testing.assert_array_equal(out, [[0, 2], [2, 0], [4, 4]])

    def test_nonfinite_or_nonmonotone_reference_fails_early(self):
        for knots in (([0, 0], [0, 1]), ([1, 0], [1, 2]), [0., np.inf], {"knots": [1.]}):
            with self.subTest(knots=knots), self.assertRaises(ValueError):
                load_reference_assets(knots)
        with self.assertRaises(ValueError):
            normalize_tpm_array(np.ones((2, 3)), self.assets, gene_mean=np.ones((3, 1)))

    def test_normalization_reads_only_required_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "assets.npz"
            np.savez(path, **self.assets, unrelated=np.array([None], dtype=object))
            pd.testing.assert_frame_equal(
                normalize_tpm_matrix(self.matrix, reference_knots=path),
                normalize_tpm_matrix(self.matrix, reference_knots=self.assets),
            )

    def test_invalid_batches_do_not_produce_empty_or_zero_predictions(self):
        for kwargs in ({"batch_size": -3}, {"batch_size": 0}, {"min_substrates": 0},
                       {"film_chunk": -1}, {"cohort_mode": "bad"}, {"site_id_format": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                predict_from_tpm(self.matrix, bundle_path="/missing.pt", **kwargs)

    def test_all_missing_sample_cannot_be_replaced_by_reference(self):
        x = self.matrix.assign(empty=np.nan)
        for operation in [lambda: normalize_tpm_matrix(x, reference_knots=self.assets),
                          lambda: _map_input_df_to_fit_z(x, self.assets, input_kind="fit_z")]:
            with self.assertRaisesRegex(ValueError, "empty"):
                operation()

    def test_duplicate_sample_names_rejected_before_pandas_mangles_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.tsv"
            path.write_text("gene\tx\tx\nA\t1\t2\n", encoding="utf-8")
            df = self.matrix.set_axis([1, "1"], axis=1)
            for frame in (path, df):
                with self.assertRaisesRegex(ValueError, "[Ss]ample"):
                    normalize_tpm_matrix(frame, reference_knots=self.assets)
                with self.assertRaisesRegex(ValueError, "[Ss]ample"):
                    compute_ksea(frame, {"K": ["A"]})

    def test_compressed_csv_preserves_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix.csv.gz"
            self.matrix.to_csv(path)
            pd.testing.assert_frame_equal(
                normalize_tpm_matrix(path, reference_knots=self.assets),
                normalize_tpm_matrix(self.matrix, reference_knots=self.assets),
            )


class ScoreContracts(unittest.TestCase):
    def test_infinite_log_values_are_not_observations(self):
        sites = pd.DataFrame({"s": [1., np.inf, -np.inf, 2.]}, index=["A", "B", "C", "K"])
        row = compute_inka(sites, {"K": ["A", "B", "C"]}, {"K": ["K"]},
                           min_substrates=2, is_log2=True).iloc[0]
        self.assertEqual(row.n_substrates, 1)
        self.assertFalse(row.covered)
        self.assertTrue(np.isnan(row.inka_score))

    def test_edge_endpoint_is_not_split_into_characters(self):
        sites = pd.DataFrame({"s": np.arange(12)}, index=[f"X:S{i}" for i in range(12)])
        out = compute_ksea(sites, {"K": "X:S1"}, min_substrates=1)
        self.assertEqual(out.iloc[0].n_substrates, 1)
        self.assertTrue(out.iloc[0].covered)

    def test_ksea_per_sample_statistics_and_partial_coverage(self):
        from scipy.stats import norm

        frame = pd.DataFrame({
            "first": np.arange(12, dtype=float),
            "second": np.arange(12, dtype=float)[::-1],
            "constant": np.ones(12),
        }, index=[f"K:S{i}" for i in range(12)])
        frame.iloc[0, 1] = np.inf
        frame.iloc[1, 1] = np.nan
        # Duplicate edges, a completely unmatched kinase, and a partially missing set.
        edges = {"B": ["K:S8", "K:S9", "K:S10"], "A": ["k:s0", "K:S0", "K:S1", "K:S2"],
                 "Z": ["missing"]}
        out = compute_ksea(frame, edges, min_substrates=2)
        self.assertEqual(out.sample_id.tolist(), ["first"] * 3 + ["second"] * 3 + ["constant"] * 3)
        self.assertEqual(out.kinase.tolist(), ["A", "B", "Z"] * 3)
        self.assertEqual(out.n_substrates.tolist(), [3, 3, 0, 1, 3, 0, 3, 3, 0])
        self.assertEqual(out.covered.tolist(), [True, True, False, False, True, False, False, False, False])
        self.assertTrue(out.loc[~out.covered, ["ksea_z", "p_value", "fdr_q"]].isna().all().all())
        z1 = (1. - 5.5) * np.sqrt(3) / np.std(np.arange(12), ddof=1)
        z2 = (9. - 5.5) * np.sqrt(3) / np.std(np.arange(12), ddof=1)
        z3 = (2. - 4.5) * np.sqrt(3) / np.std(np.arange(10), ddof=1)
        p1, p2, p3 = 2 * norm.sf(np.abs([z1, z2, z3]))
        np.testing.assert_allclose(out.loc[out.covered, "ksea_z"], [z1, z2, z3])
        np.testing.assert_allclose(out.loc[out.covered, "fdr_q"], [min(2 * p1, p2), p2, p3])

    def test_edges_with_swapped_and_incomplete_column_names(self):
        sites = pd.DataFrame({"A": range(10)}, index=[f"X:S{i}" for i in range(10)])
        table = pd.DataFrame({"site": ["X:S2", "X:S3"], "symbol": ["K", "K"]})
        result = compute_ksea(sites, table, min_substrates=2)
        self.assertEqual(result.iloc[0].kinase, "K")
        self.assertEqual(result.iloc[0].substrate_mean, 2.5)
        table.loc[0, "site"] = None
        with self.assertRaisesRegex(ValueError, "site_id"):
            compute_ksea(sites, table)

    def test_empty_edge_set_retains_schema(self):
        frame = pd.DataFrame({"S": [1.]}, index=["K:S1"])
        self.assertIn("fdr_q", compute_ksea(frame, {}).columns)
        self.assertTrue(compute_inka(frame, {}, {}).empty)


class CliOutputContracts(unittest.TestCase):
    def test_prediction_paths_are_distinct_before_loading_bundle(self):
        from scp2000.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for path in ["predicted_enzymes_422.tsv", "prediction_audit.json", "rna.tsv"]:
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "conflicts"):
                    main(["predict", "--tpm", str(out / "rna.tsv"), "--out-dir", tmp,
                          "--out-sites", str(out / path)])
            self.assertEqual(list(out.iterdir()), [])

    def test_float32_csv_round_trip_and_input_protection(self):
        from scp2000.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rna.csv"
            path.write_text("gene,one,two\nA,0.00000011,2.342432\nB,1.42,3.17\n", encoding="utf-8")
            ref = Path(tmp) / "ref.npz"
            np.savez(ref, src_knots=[0., 10.], dst_knots=[0., 10.],
                     fit_gene_mean=[0., 0.], fit_gene_sd=[3., 7.], vocab=["A", "B"])
            dest = Path(tmp) / "normalized.csv.gz"
            args = ["normalize", "--tpm", str(path), "--reference-knots", str(ref)]
            with self.assertRaisesRegex(ValueError, "conflicts"):
                main(args + ["--out", str(path)])
            self.assertEqual(main(args + ["--out", str(dest)]), 0)
            expected = normalize_tpm_matrix(path, reference_knots=ref)
            actual = pd.read_csv(dest, index_col=0).astype(np.float32)
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
