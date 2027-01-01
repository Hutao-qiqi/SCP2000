"""Unit tests for zero-touch sealing firewall guards and unified portable path resolver."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from analyses._shared import paths as scp_paths
from shared_program import biological_prior, nat204_lock, preparation, sealing, transport


def _write_seal_bundle(
    bundle_dir: Path,
    *,
    status: str = "sealed",
    m0_pass: bool = True,
    m1_authorized: bool = True,
    holdout_eval_authorized: bool = False,
    purpose: str = "production",
    corrupt_artifact_sha: bool = False,
) -> dict:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"purpose": purpose, "schema_version": "2.0"}
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (bundle_dir / "manifest.json").write_bytes(manifest_bytes)

    masks = {"fit_count": 100, "dev_count": 20}
    masks_bytes = json.dumps(masks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    masks_sha = "0" * 64 if corrupt_artifact_sha else hashlib.sha256(masks_bytes).hexdigest()
    (bundle_dir / "masks.json").write_bytes(masks_bytes)

    training_access = {"allowed_entities": ["tumor_cohort_a"], "workspace_root": str(bundle_dir), "workspace_layout": {}}
    ta_bytes = json.dumps(training_access, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (bundle_dir / "training_access.json").write_bytes(ta_bytes)

    receipt = {
        "status": status,
        "m0_pass": m0_pass,
        "m1_authorized": m1_authorized,
        "holdout_eval_authorized": holdout_eval_authorized,
        "seal_manifest_sha256": manifest_sha,
        "checks": {"zero_normal_tissue": True},
        "artifacts": {
            "manifest": {"path": "manifest.json", "sha256": manifest_sha},
            "masks": {"path": "masks.json", "sha256": masks_sha},
            "training_access": {"path": "training_access.json", "sha256": hashlib.sha256(ta_bytes).hexdigest()},
        },
    }
    receipt_bytes = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (bundle_dir / "receipt.json").write_bytes(receipt_bytes)
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
    return {
        "receipt": receipt,
        "manifest": manifest,
        "masks": masks,
        "training_access": training_access,
        "receipt_sha256": receipt_sha,
    }


class TestSealingFirewall(unittest.TestCase):
    def test_nat204_lock_hard_rejects_all_11_normal_tissue_studies(self) -> None:
        self.assertEqual(len(nat204_lock.PTM_ONLY_NORMAL_TISSUE_STUDIES), 11)
        for bad_study in sorted(nat204_lock.PTM_ONLY_NORMAL_TISSUE_STUDIES):
            with self.assertRaises(ValueError):
                nat204_lock.assert_zero_normal_tissue_studies(["PDC000120", bad_study])
        with self.assertRaises(ValueError):
            nat204_lock.assert_zero_normal_tissue_studies(["PDC000120", "PDC000120"], ["Tumor", "Normal"])
        nat204_lock.assert_zero_normal_tissue_studies(["PDC000120", "PDC000125"], ["Tumor", "Primary Tumor"])

    def test_verify_seal_bundle_and_preparation_reject_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen: list[Path] = []
            valid_dir = root / "valid"
            pub = _write_seal_bundle(valid_dir)

            verified = sealing.verify_seal_bundle(valid_dir, pub["receipt_sha256"], require_production=True, guard=seen.append)
            self.assertEqual(verified["receipt"], pub["receipt"])
            self.assertGreaterEqual(len(seen), 4)

            import inspect
            prep_src = inspect.getsource(preparation.prepare_seal)
            self.assertIn("Independent verification failed", prep_src)
            self.assertNotIn("warnings.warn", prep_src)

            with self.assertRaises((sealing.SealContractError, sealing.SealBlockedError)):
                sealing.verify_seal_bundle(valid_dir, "f" * 64, require_production=True, guard=seen.append)

            bad_art_dir = root / "bad_art"
            bad_art = _write_seal_bundle(bad_art_dir, corrupt_artifact_sha=True)
            with self.assertRaises((sealing.SealContractError, sealing.SealBlockedError)):
                sealing.verify_seal_bundle(bad_art_dir, bad_art["receipt_sha256"], require_production=True, guard=seen.append)

            bad_ho_dir = root / "bad_holdout"
            bad_ho = _write_seal_bundle(bad_ho_dir, holdout_eval_authorized=True)
            with self.assertRaises((sealing.SealContractError, sealing.SealBlockedError)):
                sealing.verify_seal_bundle(bad_ho_dir, bad_ho["receipt_sha256"], require_production=True, guard=seen.append)

            eng_dir = root / "eng"
            eng = _write_seal_bundle(eng_dir, purpose="engineering")
            old_env = os.environ.pop("SCP2000_ALLOW_ENGINEERING_SEAL", None)
            try:
                with self.assertRaises((sealing.SealContractError, sealing.SealBlockedError)):
                    sealing.verify_seal_bundle(eng_dir, eng["receipt_sha256"], require_production=True, guard=seen.append)
                with self.assertRaises((sealing.SealContractError, sealing.SealBlockedError)):
                    biological_prior._production_population(None, eng)
            finally:
                if old_env is not None:
                    os.environ["SCP2000_ALLOW_ENGINEERING_SEAL"] = old_env

    def test_transport_and_contextvar_names_restored(self) -> None:
        self.assertEqual(sealing._ACTIVE_TRANSPORT.name, "shared_program_active_transport")
        self.assertTrue(hasattr(transport, "write_transport_manifest"))
        legacy_broken = "writp" + "_pathwayport_manifest"
        self.assertFalse(hasattr(transport, legacy_broken))

    def test_audit_load_original_guard_default_path_verifies_contract_and_preparation(self) -> None:
        from shared_program import audit

        import json
        from shared_program import preparation

        contract_sha = str(
            json.loads((REPO_ROOT / "src/shared_program/audit_contract.json").read_text(encoding="utf-8"))[
                "guard_source_sha256"
            ]
        ).strip().lower()
        prep_sha = str(preparation.GUARD_SOURCE_SHA256).strip().lower()

        guard_default = audit._load_original_guard()
        self.assertTrue(callable(guard_default))
        self.assertIsNone(guard_default(["/tmp/ok_file.tsv"], ["SAMPLE_1"]))
        with self.assertRaises(PermissionError):
            guard_default(["/tmp/VAL_793/sealed.tsv"])

        for expected_sha in (contract_sha, prep_sha):
            guard = audit._load_original_guard(expected_sha)
            self.assertTrue(callable(guard))
            self.assertIsNone(guard(["/tmp/ok_file.tsv"], ["SAMPLE_1"]))
            with self.assertRaises(PermissionError):
                guard(["/tmp/VAL_793/sealed.tsv"])

        with self.assertRaises(ValueError):
            audit._load_original_guard("0" * 64)


    def test_architecture_design_identity_and_checkout_roots(self) -> None:
        from shared_program import functional, functional_launch

        ident = functional.architecture_design_identity()
        self.assertIn("sha256", ident)
        self.assertEqual(len(ident["sha256"]), 64)
        self.assertEqual(functional_launch.CHECKOUT.resolve(), REPO_ROOT.resolve())
        self.assertEqual(preparation.RUNNING_CHECKOUT.resolve(), REPO_ROOT.resolve())

    def test_shared_program_registration_importable(self) -> None:
        from shared_program import registration

        self.assertEqual(registration.PURPOSE_ID, "human_shared_program")
        self.assertTrue(callable(registration.same_purpose))

    def test_verify_seal_bundle_fail_closed_hardening(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen: list[Path] = []
            valid_dir = root / "valid"
            pub = _write_seal_bundle(valid_dir)

            # (a) guard=None must raise SealBlockedError in production mode
            with self.assertRaises(sealing.SealBlockedError):
                sealing.verify_seal_bundle(valid_dir, pub["receipt_sha256"], require_production=True, guard=None)

            # (b1) empty expected_receipt_sha256 must fail closed
            with self.assertRaises(sealing.SealContractError):
                sealing.verify_seal_bundle(valid_dir, "", require_production=True, guard=seen.append)

            # (b2) missing artifact sha256 must fail closed
            no_art_sha_dir = root / "no_art_sha"
            no_art = _write_seal_bundle(no_art_sha_dir)
            rec = json.loads((no_art_sha_dir / "receipt.json").read_text(encoding="utf-8"))
            del rec["artifacts"]["masks"]["sha256"]
            rec_bytes = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
            (no_art_sha_dir / "receipt.json").write_bytes(rec_bytes)
            with self.assertRaises(sealing.SealContractError):
                sealing.verify_seal_bundle(
                    no_art_sha_dir,
                    hashlib.sha256(rec_bytes).hexdigest(),
                    require_production=True,
                    guard=seen.append,
                )

            # (b3) missing seal_manifest_sha256 must fail closed in production mode
            no_man_sha_dir = root / "no_man_sha"
            _write_seal_bundle(no_man_sha_dir)
            rec2 = json.loads((no_man_sha_dir / "receipt.json").read_text(encoding="utf-8"))
            del rec2["seal_manifest_sha256"]
            rec2_bytes = json.dumps(rec2, sort_keys=True, separators=(",", ":")).encode("utf-8")
            (no_man_sha_dir / "receipt.json").write_bytes(rec2_bytes)
            with self.assertRaises(sealing.SealContractError):
                sealing.verify_seal_bundle(
                    no_man_sha_dir,
                    hashlib.sha256(rec2_bytes).hexdigest(),
                    require_production=True,
                    guard=seen.append,
                )

            # (c) path traversal in artifact entry must fail closed before reading
            outside = root / "outside.json"
            outside_bytes = b'{"secret":true}'
            outside.write_bytes(outside_bytes)
            trav_dir = root / "trav"
            _write_seal_bundle(trav_dir)
            rec3 = json.loads((trav_dir / "receipt.json").read_text(encoding="utf-8"))
            rec3["artifacts"]["masks"] = {
                "path": "../outside.json",
                "sha256": hashlib.sha256(outside_bytes).hexdigest(),
            }
            rec3_bytes = json.dumps(rec3, sort_keys=True, separators=(",", ":")).encode("utf-8")
            (trav_dir / "receipt.json").write_bytes(rec3_bytes)
            with self.assertRaises(sealing.SealContractError):
                sealing.verify_seal_bundle(
                    trav_dir,
                    hashlib.sha256(rec3_bytes).hexdigest(),
                    require_production=True,
                    guard=seen.append,
                )

    def test_verified_documents_skips_missing_brief_and_raises_for_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)
            design_path = checkout / "docs/design.md"
            design_path.parent.mkdir(parents=True, exist_ok=True)
            design_bytes = b"# Design\n"
            design_path.write_bytes(design_bytes)
            docs = {
                "design": ("docs/design.md", hashlib.sha256(design_bytes).hexdigest()),
                "brief": ("docs/missing_brief.md", "0" * 64),
            }
            res = preparation.verified_documents(checkout, documents=docs)
            self.assertIn("design", res)
            self.assertNotIn("brief", res)

            missing_req = {"design": ("docs/missing_design.md", "0" * 64)}
            with self.assertRaises(FileNotFoundError):
                preparation.verified_documents(checkout, documents=missing_req)

    def test_holdout_guards_are_case_insensitive(self) -> None:
        from shared_program import audit, functional_launch

        guard = audit._load_original_guard()
        tr = functional_launch._RemoteContentHashTransport({"root": {"path": "/tmp/ws"}})
        for token in ("val_793", "VaL793", "cptac_nat_not_in_split", "pxd068672", "Pxd070680", "New_Sealed_Val"):
            with self.assertRaises(PermissionError):
                guard([f"/tmp/ws/{token}/file.tsv"])
            with self.assertRaises(PermissionError):
                guard(["/tmp/ws/ok.tsv"], [f"id_{token}"])
            with self.assertRaises(PermissionError):
                tr.require_declared(f"/tmp/ws/{token}/file.tsv")

    def test_final_release_guard_out_dir_prefix_boundary_blocks_sibling_sealed_path(self) -> None:
        import types
        from unittest import mock

        guard_file = REPO_ROOT / "src/shared_program/final_release_guard.py"
        try:
            from shared_program import final_release_guard as frg
        except ModuleNotFoundError:
            stubs: dict[str, types.ModuleType] = {}
            for dep in ("h5py", "numpy", "pandas", "torch"):
                if dep not in sys.modules:
                    mod = types.ModuleType(dep)
                    if dep == "h5py":
                        mod.File = type("_DummyH5File", (), {})  # type: ignore[attr-defined]
                    elif dep == "torch":
                        mod.no_grad = lambda: (lambda fn: fn)  # type: ignore[attr-defined]
                    stubs[dep] = mod
            with mock.patch.dict(sys.modules, stubs):
                spec = importlib.util.spec_from_file_location("_test_final_release_guard", str(guard_file))
                assert spec and spec.loader
                frg = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(frg)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "run"
            out_dir.mkdir()
            sibling_dir = root / "run_val_793"
            sibling_dir.mkdir()
            sibling_sealed = sibling_dir / "val_rna.npy"
            sibling_sealed.write_bytes(b"sealed")
            inside_out = out_dir / "val_rna.npy"

            auditor = frg.SealedHoldoutZeroTouchAuditor(root, allow_sealed=False, out_dir=out_dir)
            # A file truly inside out_dir is exempt, while a sibling sharing the string prefix is NOT.
            self.assertIsNone(auditor.classify_sealed_path(inside_out))
            self.assertEqual(auditor.classify_sealed_path(sibling_sealed), "VAL_793")
            with auditor:
                with self.assertRaises(PermissionError):
                    open(sibling_sealed, "rb")


class TestUnifiedPathsResolver(unittest.TestCase):
    def test_canonical_and_legacy_precedence(self) -> None:
        fake = Path("/tmp/fake_scp2000")
        env = {
            "SCP2000_SOURCE_DATA_ROOT": "/canon/source",
            "REPRO_DATA_DIR": "/legacy/repro",
            "SCP2000_RAW_COHORTS_ROOT": "/canon/raw",
            "SCP_ROOT": "/legacy/scp",
            "SCP2000_INTERMEDIATES_ROOT": "/canon/inter",
            "SCP2000_BUNDLE_PATH": "/canon/weights/ensemble.pt",
            "SCP2000_ASSETS_PATH": "/canon/weights/assets.npz",
        }
        self.assertEqual(scp_paths.get_source_data_root(repo_root=fake, env=env), Path("/canon/source"))
        self.assertEqual(scp_paths.get_raw_cohorts_root(repo_root=fake, env=env), Path("/canon/raw"))
        self.assertEqual(scp_paths.get_intermediates_root(repo_root=fake, env=env), Path("/canon/inter"))
        self.assertEqual(scp_paths.get_bundle_path(repo_root=fake, env=env), Path("/canon/weights/ensemble.pt"))
        self.assertEqual(scp_paths.get_assets_path(repo_root=fake, env=env), Path("/canon/weights/assets.npz"))
        self.assertEqual(scp_paths.get_source_data_root(repo_root=fake, env={"REPRO_DATA_DIR": "/old/sd"}), Path("/old/sd"))

    def test_tier_guidance_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx2:
                scp_paths.require_tier2_path(Path(tmp) / "missing.h5", description="CPTAC cohort", module_id="M01", tier=2)
            self.assertIn("Tier 2", str(ctx2.exception))
            self.assertIn("data/SOURCE_DATA_MANIFEST.tsv", str(ctx2.exception))

    def test_fs_tokens_resolve_registered_data_file_strips_data_root_placeholder(self) -> None:
        fs_tokens_path = REPO_ROOT / "figures/_lib/fs_tokens.py"
        spec = importlib.util.spec_from_file_location("scp2000_fs_tokens_test", str(fs_tokens_path))
        assert spec and spec.loader
        fs_tokens = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fs_tokens)

        env_keys = ("SCP2000_DATA_ROOT", "SCP2000_SOURCE_DATA_ROOT", "FS_PANELS_ROOT", "REPRO_DATA_DIR")
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                target = tmp_root / "supplementary_tables" / "Table_S1.xlsx"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"PK\x03\x04dummy")
                panels_tsv = tmp_root / "PANELS.tsv"
                panels_tsv.write_text("panel_id\tcurrent_file\n", encoding="utf-8")

                for k in env_keys:
                    os.environ.pop(k, None)
                os.environ["SCP2000_SOURCE_DATA_ROOT"] = str(tmp_root)

                resolved = fs_tokens._resolve_registered_data_file(
                    "${SCP2000_DATA_ROOT}/supplementary_tables/Table_S1.xlsx",
                    panels_tsv,
                )
                self.assertNotIn("${SCP2000_DATA_ROOT}", str(resolved))
                self.assertTrue(resolved.is_file(), f"Expected resolved file to exist: {resolved}")
                self.assertEqual(resolved.resolve(), target.resolve())
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_archive_aliases_and_intermediate_resolution(self) -> None:
        leg_dir = "E" + "_422"
        leg_pth = "E_" + "tr" + "ans"
        sample_map = {
            f"cohort/{leg_dir}": [1.0, 2.0],
            f"cohort/{leg_pth}": [3.0, 4.0],
        }
        self.assertEqual(scp_paths.read_archive(sample_map, "cohort/K_direct"), [1.0, 2.0])
        self.assertEqual(scp_paths.read_archive(sample_map, "cohort/P_pathway"), [3.0, 4.0])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            nested = tmp_p / "experiments/expert_runs/sub/file.npz"
            nested.parent.mkdir(parents=True, exist_ok=True)
            nested.write_bytes(b"ok")
            hit = scp_paths.resolve_server_intermediate(
                tmp_p, "experiments/expert_runs", "sub/file.npz",
                env={"SCP2000_INTERMEDIATES_ROOT": str(tmp_p)},
            )
            self.assertEqual(hit.resolve(), nested.resolve())
            leg_h5 = tmp_p / f"{leg_pth}.h5"
            leg_h5.write_bytes(b"h5")
            self.assertEqual(scp_paths.resolve_archive_file(tmp_p, "P_pathway.h5").resolve(), leg_h5.resolve())



class TestTaskBlockPaths(unittest.TestCase):
    def test_task_block_run_root_isolates_outputs_and_blocks_bulk_archive(self) -> None:
        tbp_path = REPO_ROOT / "analyses/fig1_atlas_benchmarks/causal_phospho_validation/code/task_block_paths.py"
        spec = importlib.util.spec_from_file_location("scp2000_task_block_paths_test", str(tbp_path))
        assert spec and spec.loader
        tbp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tbp)

        old_repro = os.environ.pop("REPRO_OUT_DIR", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / "ws"
                (ws / "experiments/bulk/task_block1").mkdir(parents=True)
                (ws / "tmp").mkdir(parents=True)

                # Blocking canonical archive paths
                with self.assertRaises(ValueError):
                    tbp.run_root(ws / "experiments/bulk/task_block1", ws, fresh=True)

                # Fresh isolated run creates .module21 marker
                run_dir = ws / "tmp/fresh_run"
                resolved = tbp.run_root(run_dir, ws, fresh=True)
                self.assertEqual(resolved, run_dir.resolve())
                self.assertTrue((run_dir / ".module21").is_file())

                # Follow-up stage accepts initialized run_dir
                self.assertEqual(tbp.run_root(run_dir, ws, fresh=False), run_dir.resolve())

                # Fresh run refuses non-empty initialized directory
                with self.assertRaises(FileExistsError):
                    tbp.run_root(run_dir, ws, fresh=True)
        finally:
            if old_repro is not None:
                os.environ["REPRO_OUT_DIR"] = old_repro


if __name__ == "__main__":
    unittest.main()
