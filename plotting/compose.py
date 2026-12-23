#!/usr/bin/env python3
"""Render publication figures (174 x 225 mm) from <Fig>/LAYOUT.tsv using _lib/ chart masters.

Supports both:
  1. Pre-populated <Fig>/data/*.tsv produced by Stage-B `<Fig>/prep.py`.
  2. Direct Stage-A cold-start rendering from the unpacked Source Data archive
     (`SCP2000_Source_Data_and_Tables_S1_to_S6.zip` / `curated_panels/*.tsv`) via
     `--source-data /path/to/dataset` or `FS_PANELS_ROOT=/path/to/dataset`.

Usage:
    python3 compose.py FigS2 --source-data /path/to/dataset_staging
    python3 compose.py Fig5 --source-data /path/to/dataset_staging --skip-missing-images
    python3 compose.py Fig2 Fig3 FigS8 --out-dir ./rendered
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
LIB_DIR = HERE / "_lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import fs_tokens as fs  # noqa: E402
import masters  # noqa: E402

PAGE_W, PAGE_H = 174.0, 225.0
SELF_INSET = {"bar_grouped", "bar_dots", "image"}
REQUIRED_COLS = ("panel", "legend", "title", "x_mm", "y_mm", "w_mm", "h_mm", "type", "table", "query", "kwargs")
EXCEL_TAB_MAX_LEN = 31


def _resolve_curated_panels_dir(cli_source_data: Path | None = None) -> Path | None:
    roots = []
    if cli_source_data is not None:
        roots.append(Path(cli_source_data).expanduser().resolve())
    env_root = os.environ.get("FS_PANELS_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root).expanduser().resolve())
    roots.extend([HERE.parent / "curated_panels", HERE.parents[1] / "curated_panels" if len(HERE.parents) > 1 else HERE])
    for r in roots:
        if (r / "curated_panels").is_dir():
            return (r / "curated_panels").resolve()
        if r.is_dir() and any(r.glob("Fig*.tsv")):
            return r.resolve()
    return None


def resolve_panel_table(
    fig_id: str,
    fig_dir: Path,
    row: dict[str, str],
    curated_dir: Path | None = None,
) -> Path | None:
    tab_raw = (row.get("table") or "").strip()
    if not tab_raw:
        return None
    direct = Path(tab_raw) if tab_raw.startswith("/") else (fig_dir / tab_raw)
    if direct.is_file():
        return direct
    in_data = fig_dir / "data" / Path(tab_raw).name
    if in_data.is_file():
        return in_data
    if (row.get("type") or "").strip() == "image" or curated_dir is None or not curated_dir.is_dir():
        return None

    stem = Path(tab_raw).stem
    panel_let = (row.get("panel") or row.get("legend") or "").strip()
    bases = []
    if panel_let:
        bases.append(f"{fig_id}_{panel_let}_{stem}")
    bases.append(f"{fig_id}_{stem}")
    bases.append(stem)

    tsv_index = {p.name.lower(): p for p in curated_dir.glob("*.tsv") if p.is_file()}
    cands = [f"{b}.tsv" for b in bases] + [f"{b[:EXCEL_TAB_MAX_LEN]}.tsv" for b in bases if len(b) > EXCEL_TAB_MAX_LEN]
    for c in cands:
        if c.lower() in tsv_index:
            return tsv_index[c.lower()]

    fig_pref = f"{fig_id}_".lower()
    best: tuple[int, int, Path] | None = None
    target_lows = [b.lower() for b in bases[:2]] if panel_let else [bases[0].lower()]
    for low_name, path in tsv_index.items():
        if not low_name.startswith(fig_pref):
            continue
        c_stem = path.stem.lower()
        for t_low in target_lows:
            common = len(os.path.commonprefix([c_stem, t_low]))
            shorter = min(len(c_stem), len(t_low))
            if (t_low.startswith(c_stem) or c_stem.startswith(t_low)) and shorter >= min(16, len(fig_pref) + 4):
                score = (common, -abs(len(c_stem) - len(t_low)))
                if best is None or score > (best[0], best[1]):
                    best = (score[0], score[1], path)
    if best is not None:
        return best[2]
    return None


def read_layout(fig_dir: Path) -> list[dict[str, str]]:
    layout_p = fig_dir / "LAYOUT.tsv"
    if not layout_p.is_file():
        raise FileNotFoundError(f"Missing LAYOUT.tsv in {fig_dir}")
    with layout_p.open("r", encoding="utf-8", newline="") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        if not rdr.fieldnames or any(c not in rdr.fieldnames for c in REQUIRED_COLS):
            raise ValueError(f"Invalid LAYOUT.tsv header in {layout_p}; expected {REQUIRED_COLS}")
        rows = [r for r in rdr if any(r.values())]
    return [r for r in rows if not (r.get("panel") or "").startswith("#")]


def validate_layout(
    fig_id: str,
    rows: list[dict[str, str]],
    fig_dir: Path,
    *,
    curated_dir: Path | None = None,
    skip_missing_images: bool = False,
) -> dict[int, Path | None]:
    known_types = set(masters.TYPES) | {"image"}
    errs = []
    resolved_map: dict[int, Path | None] = {}
    for idx, r in enumerate(rows, start=2):
        t = (r.get("type") or "").strip()
        if t not in known_types:
            errs.append(f"Row {idx}: unknown chart type {t!r}")
        if fig_id == "Fig7" and t != "image":
            resolved_map[idx] = None
        elif fig_id == "Fig4" and (r.get("panel") or "") in set("IJKLMN"):
            resolved_map[idx] = None
        else:
            resolved = resolve_panel_table(fig_id, fig_dir, r, curated_dir=curated_dir)
            resolved_map[idx] = resolved
            if resolved is None:
                if t == "image" and skip_missing_images:
                    pass
                else:
                    errs.append(
                        f"Row {idx} (panel {r.get('panel') or r.get('legend') or '?'}): missing {r.get('table')!r}. "
                        f"Run `{fig_id}/prep.py` or pass `--source-data /path/to/SCP2000_Source_Data` "
                        "(add `--skip-missing-images` for chart-only offline verification)."
                    )
        for k in ("x_mm", "y_mm", "w_mm", "h_mm"):
            try:
                float(r[k])
            except (TypeError, ValueError):
                errs.append(f"Row {idx}: non-numeric geometry {k}={r.get(k)!r}")
    if errs:
        raise ValueError("LAYOUT.tsv validation failed:\n  " + "\n  ".join(errs))
    return resolved_map


def compose_one(
    fig_id: str,
    *,
    out_dir: Path | None = None,
    dpi: int | None = None,
    source_data: Path | None = None,
    skip_missing_images: bool = False,
) -> tuple[Path, Path]:
    fig_dir = HERE / fig_id
    if not fig_dir.is_dir():
        raise FileNotFoundError(f"Figure directory not found: {fig_dir}")
    out = out_dir if out_dir is not None else Path(os.environ.get("FS_OUT_DIR", str(fig_dir / "out")))
    out.mkdir(parents=True, exist_ok=True)
    curated_dir = _resolve_curated_panels_dir(source_data)

    os.environ["FS_FIG"] = fig_id
    fs.apply(out_dir=str(out))
    rows = read_layout(fig_dir)
    resolved_map = validate_layout(
        fig_id, rows, fig_dir, curated_dir=curated_dir, skip_missing_images=skip_missing_images
    )

    meta_path = fig_dir / "data" / "PANEL_META.json"
    panel_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4), dpi=300, facecolor="white")
    used: list[str] = []

    for idx, r in enumerate(rows, start=2):
        meta_row = dict(panel_meta.get(r["table"]) or panel_meta.get(Path(r["table"]).name) or {})
        x, y, w, h = (float(r[k]) for k in ("x_mm", "y_mm", "w_mm", "h_mm"))
        tab = resolved_map.get(idx)
        if tab is not None:
            used.append(str(tab))
        row_title = meta_row.pop("title", None) or r.get("title")
        title_h = 4.2 if row_title else ((0.4 if r["type"] == "embedding" else 3.2) if r.get("panel") else 0.0)
        if fig_id == "Fig7" and r["type"] == "image":
            title_h = 0.0
        if r.get("panel") and fig_id != "Fig7":
            fig.text(x / PAGE_W, 1 - y / PAGE_H, r["panel"], fontsize=9.2, fontweight="bold", ha="left", va="top")
        if row_title and fig_id not in {f"Fig{i}" for i in range(2, 8)}:
            fig.text((x + (4.0 if r.get("panel") else 0)) / PAGE_W, 1 - (y + 0.3) / PAGE_H, row_title,
                     fontsize=7.25, ha="left", va="top")

        if r["type"] not in SELF_INSET:
            x, w, h = x + 12.5, w - 13.5, h - 8.0
            y += 3.5
            h -= 3.5
        if fig_id == "Fig4" and r.get("panel") in set("IJKLMN"):
            continue
        if fig_id == "Fig7" and r["type"] != "image":
            continue

        ax = fig.add_axes([x / PAGE_W, 1 - (y + h) / PAGE_H, w / PAGE_W, (h - title_h) / PAGE_H])
        if r["type"] == "image":
            if tab is None and skip_missing_images:
                ax.set_facecolor("#F3F4F6")
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#D1D5DB")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.5, 0.5, "Schematic asset:\n" + Path(r["table"]).name,
                        ha="center", va="center", fontsize=6.5, color="#6B7280", transform=ax.transAxes)
                continue
            assert tab is not None
            ax.imshow(Image.open(tab), **({"interpolation": "lanczos"} if fig_id in {f"Fig{i}" for i in range(2, 8)} else {}))
            ax.axis("off")
            vec_p = Path(tab).with_suffix(".vec.json")
            if vec_p.is_file():
                vec = json.loads(vec_p.read_text(encoding="utf-8"))
                vw, vh = float(vec["w_mm"]), float(vec["h_mm"])
                ax.images[-1].set_extent([0.0, vw, vh, 0.0])
                ax.set_xlim(0.0, vw)
                ax.set_ylim(vh, 0.0)
                for rec in vec.get("rects", []):
                    ax.add_patch(plt.Rectangle((rec["x"], rec["y"]), rec["w"], rec["h"],
                                 facecolor=rec.get("fc", "none"), edgecolor=rec.get("ec", "none"),
                                 linewidth=rec.get("lw", 0.0), zorder=rec.get("z", 5)))
                for circ in vec.get("circles", []):
                    ax.add_patch(plt.Circle((circ["x"], circ["y"]), circ["r"],
                                 facecolor=circ.get("fc", "#000000"), edgecolor="none", zorder=circ.get("z", 5)))
                for ln in vec.get("lines", []):
                    ax.plot(ln["xs"], ln["ys"], color=ln.get("color", "#111827"),
                            lw=ln.get("lw", 1.2), solid_capstyle="butt", zorder=ln.get("z", 6))
                for txt in vec.get("texts", []):
                    kw_t = dict(color=txt.get("color", "#1F2937"), fontsize=float(txt.get("fs", 6.5)),
                                fontweight=txt.get("fw", "normal"), ha=txt.get("ha", "center"),
                                va=txt.get("va", "center"), zorder=txt.get("z", 8))
                    if txt.get("bbox"):
                        kw_t["bbox"] = txt["bbox"]
                    ax.text(txt["x"], txt["y"], txt["s"], **kw_t)
        else:
            assert tab is not None
            df = pd.read_csv(
                tab,
                sep="\t" if tab.suffix in (".tsv", ".txt") else ",",
                keep_default_na=False,
                na_values=["", "NaN", "nan", "NA", "N/A"],
            )
            if r.get("query"):
                df = df.query(r["query"])
            kw = json.loads(r["kwargs"]) if r.get("kwargs") else {}
            kw.update(meta_row)
            masters.get(r["type"])(df, ax=ax, **kw)

    data_dir = fig_dir / "data"
    if fig_id == "Fig7" and data_dir.is_dir():
        from render_target_stories import render as render_fig7
        render_fig7(fig, data_dir, rows)
    elif fig_id in {f"Fig{i}" for i in range(2, 7)} | {"FigS22"} and data_dir.is_dir():
        from refine_main import align
        align(fig, fig_id, data_dir)
        if fig_id == "Fig4":
            from refine_boundary import render as render_fig4_boundary
            used.extend(render_fig4_boundary(fig, data_dir, rows))

    pdf_out = out / f"{fig_id}.pdf"
    png_out = out / f"{fig_id}.png"
    eff_dpi = dpi if dpi is not None else (600 if fig_id == "Fig4" else 300)
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=eff_dpi)
    plt.close(fig)

    ut_path = out / "USED_TABLES.json"
    ut_obj = json.loads(ut_path.read_text(encoding="utf-8")) if ut_path.is_file() else {}
    ut_obj["layout_tables"] = used
    ut_path.write_text(json.dumps(ut_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return pdf_out, png_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compose publication figure plates from LAYOUT.tsv and _lib/ chart masters.")
    ap.add_argument("figures", nargs="+", help="Figure folder ID(s), e.g. FigS2 Fig5")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional output directory override")
    ap.add_argument("--dpi", type=int, default=None, help="Optional PNG raster DPI override (default: 300; 600 for Fig4)")
    ap.add_argument("--source-data", type=Path, default=None, help="Path to unpacked Source Data root or curated_panels/")
    ap.add_argument("--skip-missing-images", action="store_true", help="Render labeled placeholders for unrendered schematic PNGs")
    args = ap.parse_args(argv)
    for fig_id in args.figures:
        pdf_p, png_p = compose_one(
            fig_id,
            out_dir=args.out_dir,
            dpi=args.dpi,
            source_data=args.source_data,
            skip_missing_images=args.skip_missing_images,
        )
        print(f"OK: {fig_id} -> {pdf_p}, {png_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
