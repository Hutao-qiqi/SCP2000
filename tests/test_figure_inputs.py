"""Cold-checkout tests for the public figure composition entry point."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PLOT_DEPS = all(importlib.util.find_spec(pkg) for pkg in ("matplotlib", "PIL"))


@unittest.skipUnless(PLOT_DEPS, "Install the plotting extra")
class FigureInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("compose", ROOT / "figures/compose.py")
        cls.compose = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.compose)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.curated = self.data / "curated_panels"
        self.curated.mkdir()

    def test_source_root_and_provenance_scoped_to_render(self):
        module = self.compose
        first = self.data / "first"
        first.mkdir()
        with patch.dict(os.environ, {"FS_FIG": "earlier", "FS_PANELS_ROOT": str(first)}):
            with self.assertRaisesRegex(RuntimeError, "test exception"):
                with module._figure_context("Fig5", self.data) as sources:
                    self.assertEqual(os.environ["FS_PANELS_ROOT"], str(self.data.resolve()))
                    sources["table"] = {}
                    module.plt.figure()
                    raise RuntimeError("test exception")
            self.assertEqual(os.environ["FS_FIG"], "earlier")
            self.assertEqual(os.environ["FS_PANELS_ROOT"], str(first))
            with module._figure_context("Fig6", self.data) as sources:
                self.assertFalse(sources)

    def test_unknown_source_does_not_fall_back_to_environment(self):
        with patch.dict(os.environ, {"SCP2000_SOURCE_DATA_ROOT": str(self.data)}):
            with self.assertRaises(FileNotFoundError):
                self.compose._resolve_source_data(self.data / "absent")

    def test_geometry_is_checked_before_rendering(self):
        image = self.data / "input.png"
        image.touch()
        row = dict(type="image", table=image.name, x_mm=0, y_mm=0, h_mm=10)
        for width in ["inf", "nan", "0", "-2"]:
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "geometry"):
                self.compose.validate_layout("Fig2", [dict(row, w_mm=width)], self.data)

    def test_figure7_requires_true_inputs_even_if_legacy_slots_exist(self):
        module = self.compose
        fig = module.HERE / "Fig7"
        with patch.dict(os.environ, {"SCP2000_EC_UMAP": str(self.data / "unknown.npz"),
                                     "SCP_XENIUM_DIR": str(self.data)}):
            with self.assertRaisesRegex(ValueError, "SCP2000_EC_UMAP") as caught:
                module.compose_one("Fig7", source_data=self.data, dry_run=True)
            self.assertIn("SCP_XENIUM_DIR", str(caught.exception))
            module.validate_layout("Fig7", module.read_layout(fig), fig, skip_missing_images=True)

    def test_reject_changed_spatial_input(self):
        import render_xenium

        path = self.data / "changed.npz"
        path.write_bytes(b"unrelated file")
        with patch.dict(os.environ, {"SCP2000_EC_UMAP": str(path)}):
            with self.assertRaisesRegex(ValueError, "7N"):
                render_xenium.endothelial_input(self.data)

    def test_spatial_scale_is_computed_from_sample_positions(self):
        from refine_boundary import _grid_spacing

        coords = pd.DataFrame({"x_um": [15, 50, 85], "y_um": [30, 65, 100]})
        self.assertEqual(_grid_spacing(coords), 35)
        with self.assertRaises(ValueError):
            _grid_spacing(coords.assign(x_um=[10, 45, 92]))

    def test_custom_contour_does_not_inherit_reference_statistic(self):
        fig = self.compose.HERE / "Fig2"
        path = self.curated / "Fig2_D_C1_crossmodal_contour.tsv"
        path.write_text("x\ty\tgroup\n1\t2\tA\n", encoding="utf-8")
        rows = [{"table": "data/C1_crossmodal_contour.tsv", "type": "scatter"}]
        with self.compose._layout_inputs(fig, rows, {2: path}, [], self.curated, []) as staged:
            self.assertTrue((staged / "C1_crossmodal_contour.tsv").is_file())
            self.assertFalse((staged / "PANEL_META.json").exists())
        self.assertFalse(staged.exists())

    def test_two_figures_have_independent_manifests_and_render_superscripts(self):
        from PIL import Image

        module = self.compose
        for label in ["Fig8", "Fig9"]:
            folder = self.data / label
            folder.mkdir()
            Image.new("RGB", (12, 12), "blue").save(folder / (label + ".png"))
            (folder / "LAYOUT.tsv").write_text(
                "\t".join(module.REQUIRED_COLS) + "\n"
                + f"A\tA\t10⁻⁶\t10\t10\t30\t30\timage\t{label}.png\t\t{{}}\n",
                encoding="utf-8",
            )
        out = self.data / "out"
        with patch.object(module, "HERE", self.data), warnings.catch_warnings():
            warnings.filterwarnings("error", message="Glyph .* missing from .*font.*")
            module.main(["Fig8", "Fig9", "--out-dir", str(out), "--dpi", "40"])
        for label in ["Fig8", "Fig9"]:
            manifest = json.loads((out / label / "USED_TABLES.json").read_text())
            self.assertEqual([Path(f).stem for f in manifest["layout_tables"]], [label])
            self.assertTrue((out / label / (label + ".pdf")).is_file())

    def test_architecture_artwork_ships_with_checkout(self):
        from PIL import Image

        with Image.open(ROOT / "figures/Fig1/assets/SCP2000_Fig1a.png") as image:
            self.assertGreater(image.width, 3000)
            image.verify()
