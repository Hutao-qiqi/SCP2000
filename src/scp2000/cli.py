"""Provide the command-line interface for SCP2000 model inspection, RNA normalization, inference, and KSEA scoring.

Exposes subcommands that load the model manifest, verify frozen ensemble checkpoints, map expression matrices onto the reference coordinate, predict site phosphorylation and enzyme activities from RNA, and write tabular outputs with audit metadata for reproducible phosphoproteomic analyses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from ._matrix import delimiter
from .bundle import resolve_assets_path, resolve_bundle_path
from .calibration import configure_deterministic_float32
from .inference import inspect_frozen_ensemble_bundle, predict_from_tpm
from .ksea import compute_ksea
from .manifest import load_model_manifest
from .preprocessing import normalize_tpm_matrix


def _cmd_info(_args: argparse.Namespace) -> int:
    print(json.dumps(load_model_manifest(), indent=2))
    return 0


def _cmd_inspect_bundle(args: argparse.Namespace) -> int:
    bundle_p = args.bundle or args.bundle_pos
    if not bundle_p:
        raise SystemExit("error: --bundle <path> is required")
    summary = inspect_frozen_ensemble_bundle(
        bundle_p,
        expected_sha256=args.sha256,
        verify_checksum=not args.skip_checksum,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _check_destinations(outputs: dict[str, Path], *inputs: str | Path | None) -> None:
    """Catch accidental overwrites before loading data or starting inference."""
    claimed = {Path(path).expanduser().resolve(): "input" for path in inputs if path}
    for label, output in outputs.items():
        dest = output.resolve()
        if dest in claimed:
            raise ValueError(f"Output path for {label} conflicts with {claimed[dest]}: {dest}")
        if dest.is_dir():
            raise IsADirectoryError(f"Expected an output file for {label}: {dest}")
        claimed[dest] = label


def _write_frame(frame, path: Path, *, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Nine significant digits preserve float32 on re-import, including small effects.
    frame.to_csv(path, sep=delimiter(path), index=index, float_format="%.9g")


def _cmd_normalize(args: argparse.Namespace) -> int:
    configure_deterministic_float32()
    out = Path(args.out).expanduser()
    _check_destinations({"normalized matrix": out}, args.tpm, args.reference_knots, args.bundle)
    norm_df = normalize_tpm_matrix(
        args.tpm,
        reference_knots=args.reference_knots,
        output_scale=args.output_scale,
        input_kind=args.input_kind,
        allow_synthetic_reference=bool(args.allow_synthetic_reference),
        bundle_path=args.bundle,
    )
    _write_frame(norm_df, out)
    print(f"Saved normalized matrix ({norm_df.shape[0]} x {norm_df.shape[1]}, scale={args.output_scale}) to {out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    configure_deterministic_float32()
    if not args.out_dir and not args.out_sites:
        raise SystemExit("error: specify --out-dir <directory> and/or --out-sites <sites.tsv>")

    outputs = {}
    if args.out_dir:
        directory = Path(args.out_dir).expanduser()
        outputs = {
            "sites": directory / "predicted_sites_Y.tsv",
            "f_parent": directory / "predicted_parent_F.tsv",
            "d_dynamic": directory / "predicted_dynamic_D.tsv",
            "enzymes": directory / "predicted_enzymes_422.tsv",
            "ksea": directory / "predicted_ksea.tsv",
            "audit": directory / "prediction_audit.json",
        }
    for name in ("sites", "enzymes", "ksea"):
        path = getattr(args, f"out_{name}")
        if path:
            outputs[name] = Path(path).expanduser()
    bundle = resolve_bundle_path(args.bundle)
    assets = resolve_assets_path(args.assets, bundle_path=bundle)
    _check_destinations(outputs, args.tpm, args.edges, bundle, assets)

    res = predict_from_tpm(
        args.tpm,
        bundle_path=args.bundle,
        assets_path=args.assets,
        expected_sha256=args.sha256,
        expected_assets_sha256=args.assets_sha256,
        verify_checksum=not args.skip_checksum,
        input_kind=args.input_kind,
        cohort_mode=args.cohort_mode,
        within_cohort_center=bool(args.within_cohort_center),
        site_id_format=args.site_id_format,
        substrate_edges=args.edges,
        min_substrates=args.min_substrates,
        device=args.device,
    )

    for name, path in outputs.items():
        if name == "audit":
            path.write_text(json.dumps(res.audit, indent=2) + "\n", encoding="utf-8")
        else:
            _write_frame(getattr(res, name), path, index=name != "ksea")
    print(f"Saved {res.sites.shape[0]} sites x {res.sites.shape[1]} samples to {outputs['sites']}")
    return 0


def _load_bundled_psp_edges(assets_arg: Optional[str] = None, bundle_arg: Optional[str] = None):
    import numpy as np
    import pandas as pd

    resolved_assets = resolve_assets_path(assets_arg, bundle_path=resolve_bundle_path(bundle_arg))
    if not resolved_assets.is_file():
        raise FileNotFoundError(
            f"SCP2000 companion inference assets not found: {resolved_assets}. "
            "Pass `--edges <edges.tsv>` explicitly or provide `scp2000_inference_assets.npz` "
            "via `weights/`, `--assets`, or `SCP2000_ASSETS_PATH`."
        )
    with np.load(resolved_assets, allow_pickle=False) as assets:
        kin = assets["psp_edge_kinases"].astype(str)
        u_sites = assets["psp_edge_uniprot_sites"].astype(str)
        g_sites = assets["psp_edge_sites"].astype(str)
    df_u = pd.DataFrame({"kinase": kin, "site_id": u_sites})
    df_g = pd.DataFrame({"kinase": kin, "site_id": g_sites})
    return pd.concat([df_u, df_g], ignore_index=True).drop_duplicates(subset=["kinase", "site_id"])


def _cmd_ksea(args: argparse.Namespace) -> int:
    configure_deterministic_float32()
    out = Path(args.out).expanduser()
    _check_destinations({"KSEA": out}, args.sites, args.edges, args.assets, args.bundle)
    edges_input = args.edges if args.edges is not None else _load_bundled_psp_edges(args.assets, getattr(args, "bundle", None))
    df = compute_ksea(args.sites, edges_input, min_substrates=args.min_substrates)
    _write_frame(df, out, index=False)
    print(f"Saved {len(df)} KSEA rows to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scp2000", description="SCP2000 CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print model configuration.")
    p_info.set_defaults(func=_cmd_info)

    p_ins = sub.add_parser("inspect-bundle", help="Inspect a checkpoint file.")
    p_ins.add_argument("bundle_pos", nargs="?", default=None)
    p_ins.add_argument("--bundle", default=None, help="Path to scp2000_frozen_ensemble.pt")
    p_ins.add_argument("--sha256", default=None)
    p_ins.add_argument("--skip-checksum", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect_bundle)

    p_norm = sub.add_parser("normalize", help="Map a gene x sample TPM matrix onto the frozen CPTAC reference coordinate.")
    p_norm.add_argument("--tpm", required=True, help="Input expression TSV/CSV (genes x samples)")
    p_norm.add_argument("--out", required=True, help="Output TSV")
    p_norm.add_argument(
        "--reference-knots",
        default=None,
        help="Path to scp2000_inference_assets.npz (auto-discovered from weights/ or SCP2000_ASSETS_PATH when omitted)",
    )
    p_norm.add_argument("--bundle", default=None, help="Optional checkpoint path used to locate sibling assets")
    p_norm.add_argument(
        "--output-scale",
        choices=("fit_z", "reference_quantile"),
        default="fit_z",
        help="Output scale: FIT-standardized z-score ('fit_z', default) or log2 reference quantile ('reference_quantile')",
    )
    p_norm.add_argument(
        "--input-kind",
        choices=("tpm", "cpm", "raw_counts", "log1p_cp10k", "log2_tpm1"),
        default="tpm",
    )
    p_norm.add_argument(
        "--allow-synthetic-reference",
        action="store_true",
        help="Explicitly allow synthetic parametric knots when reference assets are absent (for unit testing only)",
    )
    p_norm.set_defaults(func=_cmd_normalize)

    p_pred = sub.add_parser("predict", help="Run end-to-end 3-seed phosphoproteome & kinase activity inference from RNA.")
    p_pred.add_argument("--tpm", required=True, help="Input RNA expression TSV/CSV (genes x samples)")
    p_pred.add_argument("--out-dir", default=None, help="Output directory for Y_total, F, D, 422 enzymes, KSEA, and audit JSON")
    p_pred.add_argument("--out-sites", default=None, help="Explicit output TSV path for predicted site phosphorylation (Y_total)")
    p_pred.add_argument("--out-enzymes", default=None, help="Optional explicit output TSV path for 422 enzyme activities")
    p_pred.add_argument("--out-ksea", default=None, help="Optional explicit output TSV path for substrate-based KSEA scores")
    p_pred.add_argument("--bundle", default=None, help="Path to scp2000_frozen_ensemble.pt (or set SCP2000_BUNDLE_PATH)")
    p_pred.add_argument("--assets", default=None, help="Path to scp2000_inference_assets.npz (or set SCP2000_ASSETS_PATH)")
    p_pred.add_argument("--sha256", default=None)
    p_pred.add_argument("--assets-sha256", default=None, help="Optional expected SHA-256 digest for scp2000_inference_assets.npz")
    p_pred.add_argument("--skip-checksum", action="store_true")
    p_pred.add_argument(
        "--input-kind",
        choices=("tpm", "cpm", "raw_counts", "log1p_cp10k", "log2_tpm1", "fit_z"),
        default="tpm",
    )
    p_pred.add_argument(
        "--cohort-mode",
        choices=("independent", "shared_cohort"),
        default="independent",
        help="'independent' (default, sample-order invariant B=1==B=N) or 'shared_cohort' (Empirical-Bayes unseen cohort centering)",
    )
    p_pred.add_argument("--within-cohort-center", action="store_true")
    p_pred.add_argument("--site-id-format", choices=("uniprot", "gene"), default="uniprot")
    p_pred.add_argument("--edges", default=None, help="Optional custom kinase-substrate edge TSV/CSV (defaults to bundled PhosphoSitePlus edges)")
    p_pred.add_argument("--min-substrates", type=int, default=5)
    p_pred.add_argument("--device", default="cpu", help="Torch device ('cpu' or 'cuda')")
    p_pred.set_defaults(func=_cmd_predict)

    p_ksea = sub.add_parser("ksea", help="Run substrate-based KSEA on predicted sites.")
    p_ksea.add_argument("--sites", required=True, help="Site x sample TSV/CSV")
    p_ksea.add_argument(
        "--edges",
        default=None,
        help="Optional custom kinase-substrate edge TSV/CSV (defaults to bundled PhosphoSitePlus edges from scp2000_inference_assets.npz)",
    )
    p_ksea.add_argument("--assets", default=None, help="Optional path to scp2000_inference_assets.npz when --edges is omitted")
    p_ksea.add_argument("--bundle", default=None, help="Optional checkpoint path used to locate sibling assets")
    p_ksea.add_argument("--min-substrates", type=int, default=5)
    p_ksea.add_argument("--out", required=True, help="Output TSV")
    p_ksea.set_defaults(func=_cmd_ksea)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
