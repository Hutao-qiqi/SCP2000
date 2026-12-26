#!/usr/bin/env python3
"""
Command-line compositor that renders publication-sized figures (174 by 225 mm) from
per-figure layout TSV specifications and shared chart-master functions. Resolves panel
tables from local directories, curated panel archives, or Excel workbooks, validates
layout coordinates and required columns, and outputs rendered figures with optional
placeholder handling for missing images. Ensures reproducible, table-driven figure
assembly from source data.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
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


_XLSX_SHEET_CACHE: dict[Path, list[str]] = {}
_NON_DATA_SHEETS = {"readme", "index", "contents", "toc", "overview", "legend", "notes", "summary"}
TableRef = Path | tuple[Path, str]


def _resolve_source_data(cli_source_data: Path | None = None) -> tuple[Path | None, list[Path]]:
    """Return (curated_tsv_dir, xlsx_workbooks) from CLI, env vars, or defaults."""
    roots: list[Path] = []
    if cli_source_data is not None:
        roots.append(Path(os.path.expandvars(str(cli_source_data))).expanduser().resolve())
    for env_key in ("FS_PANELS_ROOT", "SCP2000_SOURCE_DATA_ROOT", "REPRO_DATA_DIR"):
        env_root = os.path.expandvars(os.environ.get(env_key, "").strip())
        if env_root:
            roots.append(Path(env_root).expanduser().resolve())
    roots.extend([HERE.parent / "curated_panels", HERE.parents[1] / "curated_panels" if len(HERE.parents) > 1 else HERE])

    curated_dir: Path | None = None
    xlsx_files: list[Path] = []
    for r in roots:
        if r.is_file() and r.suffix.lower() in (".xlsx", ".xlsm"):
            xlsx_files.append(r)
            continue
        if curated_dir is None:
            if (r / "curated_panels").is_dir():
                curated_dir = (r / "curated_panels").resolve()
            elif r.is_dir() and any(r.glob("Fig*.tsv")):
                curated_dir = r.resolve()
        if r.is_dir() and not xlsx_files:
            found = sorted(p for p in r.glob("*.xlsx") if p.is_file() and not p.name.startswith("~$"))
            if not found:
                found = sorted(p for p in r.glob("*/*.xlsx") if p.is_file() and not p.name.startswith("~$"))
            if found:
                xlsx_files = found
        if curated_dir is not None or xlsx_files:
            break
    return curated_dir, xlsx_files


def _resolve_curated_panels_dir(cli_source_data: Path | None = None) -> Path | None:
    curated_dir, _ = _resolve_source_data(cli_source_data)
    return curated_dir


def _xlsx_matches_fig(xlsx_path: Path, fig_id: str) -> bool:
    stem = xlsx_path.stem
    tag = fig_id.replace("Fig", "")
    # Exact token match: e.g. Fig6 matches Figure_6 / Fig6 / Figure6, but not Fig60 or FigS6
    pat = rf"(?<![A-Za-z0-9])(?:Figure|Fig)[ _-]*{re.escape(tag)}(?![A-Za-z0-9])"
    return re.search(pat, stem, flags=re.IGNORECASE) is not None


def _get_xlsx_sheets(xlsx_path: Path) -> list[str]:
    if xlsx_path not in _XLSX_SHEET_CACHE:
        import openpyxl  # noqa: PLC0415
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        try:
            _XLSX_SHEET_CACHE[xlsx_path] = list(wb.sheetnames)
        finally:
            wb.close()
    return _XLSX_SHEET_CACHE[xlsx_path]


def _read_table_ref(ref: TableRef) -> pd.DataFrame:
    na_vals = ["", "NaN", "nan", "NA", "N/A"]
    if isinstance(ref, tuple):
        xlsx_path, sheet_name = ref
        return pd.read_excel(xlsx_path, sheet_name=sheet_name, keep_default_na=False, na_values=na_vals)
    return pd.read_csv(
        ref,
        sep="\t" if ref.suffix in (".tsv", ".txt") else ",",
        keep_default_na=False,
        na_values=na_vals,
    )


def _format_table_ref(ref: TableRef) -> str:
    if isinstance(ref, tuple):
        return f"{ref[0]}#{ref[1]}"
    return str(ref)


def _match_candidate_stem(
    bases: list[str],
    fig_id: str,
    panel_let: str,
    index: dict[str, Any],
    *,
    is_xlsx: bool = False,
) -> Any | None:
    cands = []
    for b in bases:
        cands.append(b)
        if len(b) > EXCEL_TAB_MAX_LEN:
            cands.append(b[:EXCEL_TAB_MAX_LEN])
    for c in cands:
        key = c.lower()
        if key in index:
            return index[key]

    # When matching inside a figure-specific Excel workbook, tabs may omit the FigX_ prefix
    if is_xlsx:
        fig_pref_re = re.compile(rf"^{re.escape(fig_id)}[_ ]*", flags=re.IGNORECASE)
        stripped_bases = []
        for b in bases:
            sb = fig_pref_re.sub("", b)
            if sb and sb != b:
                stripped_bases.append(sb)
                if len(sb) > EXCEL_TAB_MAX_LEN:
                    stripped_bases.append(sb[:EXCEL_TAB_MAX_LEN])
        for c in stripped_bases:
            key = c.lower()
            if key in index:
                return index[key]

    fig_pref = f"{fig_id}_".lower()
    best: tuple[int, int, Any] | None = None
    target_lows = [b.lower() for b in bases[:2]] if panel_let else [bases[0].lower()]
    if is_xlsx:
        target_lows = list(dict.fromkeys(target_lows + [t[len(fig_pref):] for t in target_lows if t.startswith(fig_pref)]))
    for low_stem, val in index.items():
        if not is_xlsx and not low_stem.startswith(fig_pref):
            continue
        if is_xlsx and low_stem in _NON_DATA_SHEETS:
            continue
        for t_low in target_lows:
            common = len(os.path.commonprefix([low_stem, t_low]))
            shorter = min(len(low_stem), len(t_low))
            min_len = 6 if is_xlsx else min(16, len(fig_pref) + 4)
            if (t_low.startswith(low_stem) or low_stem.startswith(t_low)) and shorter >= min_len:
                score = (common, -abs(len(low_stem) - len(t_low)))
                if best is None or score > (best[0], best[1]):
                    best = (score[0], score[1], val)
    return best[2] if best is not None else None


def resolve_panel_table(
    fig_id: str,
    fig_dir: Path,
    row: dict[str, str],
    curated_dir: Path | None = None,
    xlsx_files: list[Path] | None = None,
) -> TableRef | None:
    tab_raw = (row.get("table") or "").strip()
    if not tab_raw:
        return None
    direct = Path(tab_raw) if tab_raw.startswith("/") else (fig_dir / tab_raw)
    if direct.is_file():
        return direct
    in_data = fig_dir / "data" / Path(tab_raw).name
    if in_data.is_file():
        return in_data
    if (row.get("type") or "").strip() == "image":
        img_roots: list[Path] = []
        if curated_dir is not None:
            img_roots.extend([curated_dir.parent, curated_dir])
        if xlsx_files:
            for xp in xlsx_files[:2]:
                img_roots.extend([xp.parent, xp.parent.parent])
        for env_k in ("FS_PANELS_ROOT", "SCP2000_SOURCE_DATA_ROOT", "REPRO_DATA_DIR", "SCP2000_DATA_ROOT"):
            ev = os.path.expandvars(os.environ.get(env_k, "").strip())
            if ev:
                img_roots.append(Path(ev).expanduser().resolve())
        img_roots.extend([HERE, HERE.parent])
        seen_ir: set[Path] = set()
        for ir in img_roots:
            if ir in seen_ir:
                continue
            seen_ir.add(ir)
            for cand_img in (ir / tab_raw, ir / "assets" / Path(tab_raw).name):
                if cand_img.is_file():
                    return cand_img
        return None

    stem = Path(tab_raw).stem
    panel_let = (row.get("panel") or row.get("legend") or "").strip()
    bases = []
    if panel_let:
        bases.append(f"{fig_id}_{panel_let}_{stem}")
    bases.append(f"{fig_id}_{stem}")
    bases.append(stem)

    if curated_dir is not None and curated_dir.is_dir():
        tsv_index = {p.stem.lower(): p for p in curated_dir.glob("*.tsv") if p.is_file()}
        hit = _match_candidate_stem(bases, fig_id, panel_let, tsv_index, is_xlsx=False)
        if hit is not None:
            return hit

    if xlsx_files:
        # Prefer workbooks matching this figure ID; only fall back to others if unmatched
        fig_books = [xp for xp in xlsx_files if _xlsx_matches_fig(xp, fig_id)]
        other_books = [xp for xp in xlsx_files if xp not in fig_books]
        for book_group, is_fig_specific in ((fig_books, True), (other_books, False)):
            if not book_group:
                continue
            sheet_index: dict[str, tuple[Path, str]] = {}
            for xp in book_group:
                for sh in _get_xlsx_sheets(xp):
                    key = sh.lower()
                    if key not in _NON_DATA_SHEETS and key not in sheet_index:
                        sheet_index[key] = (xp, sh)
            hit = _match_candidate_stem(bases, fig_id, panel_let, sheet_index, is_xlsx=is_fig_specific)
            if hit is not None:
                return hit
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
    xlsx_files: list[Path] | None = None,
    skip_missing_images: bool = False,
) -> dict[int, TableRef | None]:
    known_types = set(masters.TYPES) | {"image"}
    errs = []
    resolved_map: dict[int, TableRef | None] = {}
    for idx, r in enumerate(rows, start=2):
        t = (r.get("type") or "").strip()
        if t not in known_types:
            errs.append(f"Row {idx}: unknown chart type {t!r}")
        if fig_id == "Fig7" and t != "image":
            resolved_map[idx] = None
        elif fig_id == "Fig4" and (r.get("panel") or "") in set("IJKLMN"):
            resolved = resolve_panel_table(
                fig_id, fig_dir, {**r, "type": "table"}, curated_dir=curated_dir, xlsx_files=xlsx_files
            )
            resolved_map[idx] = resolved
            if resolved is None:
                errs.append(
                    f"Row {idx} (panel {r.get('panel') or r.get('legend') or '?'}): missing {r.get('table')!r}. "
                    f"Run `{fig_id}/prep.py` or pass `--source-data /path/to/SCP2000_Source_Data` "
                    "(add `--skip-missing-images` for chart-only offline verification)."
                )
        else:
            resolved = resolve_panel_table(fig_id, fig_dir, r, curated_dir=curated_dir, xlsx_files=xlsx_files)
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
    dry_run: bool = False,
) -> tuple[Path, Path]:
    fig_dir = HERE / fig_id
    if not fig_dir.is_dir():
        raise FileNotFoundError(f"Figure directory not found: {fig_dir}")
    out = out_dir if out_dir is not None else Path(os.environ.get("FS_OUT_DIR", "").strip() or str(fig_dir / "out"))
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
    curated_dir, xlsx_files = _resolve_source_data(source_data)

    if source_data is not None:
        sd_resolved = str(Path(os.path.expandvars(str(source_data))).expanduser().resolve())
        os.environ.setdefault("SCP2000_SOURCE_DATA_ROOT", sd_resolved)
    os.environ["FS_FIG"] = fig_id

    # Delegate figures that use standalone scripts without LAYOUT.tsv (e.g., Fig1, FigS1)
    if not (fig_dir / "LAYOUT.tsv").is_file():
        standalone = next(
            (p for p in (fig_dir / f"{fig_id}.py", fig_dir / f"{fig_id}_build_drawio.py") if p.is_file()),
            None,
        )
        if standalone is not None:
            is_drawio = standalone.name.endswith("_build_drawio.py")
            ret = (out / f"{fig_id}.drawio", out / f"{fig_id}.drawio") if is_drawio else (out / f"{fig_id}.pdf", out / f"{fig_id}.png")
            if dry_run:
                print(f"  [DRY-RUN] {fig_id}: no LAYOUT.tsv; delegates to standalone {standalone.name}")
                return ret
            env = os.environ.copy()
            env["FS_FIG"] = fig_id
            env["FS_OUT_DIR"] = str(out)
            if source_data is not None:
                sd_resolved = str(Path(os.path.expandvars(str(source_data))).expanduser().resolve())
                env.setdefault("SCP2000_SOURCE_DATA_ROOT", sd_resolved)
                env.setdefault("FS_PANELS_ROOT", sd_resolved)
            subprocess.run([sys.executable, str(standalone)], cwd=str(fig_dir), env=env, check=True)
            return ret

    fs.apply(out_dir=str(out))
    rows = read_layout(fig_dir)
    resolved_map = validate_layout(
        fig_id,
        rows,
        fig_dir,
        curated_dir=curated_dir,
        xlsx_files=xlsx_files,
        skip_missing_images=skip_missing_images,
    )
    if dry_run:
        for idx, r in enumerate(rows, start=2):
            ref = resolved_map.get(idx)
            ref_s = _format_table_ref(ref) if ref is not None else "<missing/skipped>"
            print(f"  [DRY-RUN] {fig_id} panel={r.get('panel') or '-':2s} type={r['type']:18s} -> {ref_s}")
        return out / f"{fig_id}.pdf", out / f"{fig_id}.png"

    meta_path = fig_dir / "data" / "PANEL_META.json"
    panel_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4), dpi=300, facecolor="white")
    used: list[str] = []

    for idx, r in enumerate(rows, start=2):
        meta_row = dict(panel_meta.get(r["table"]) or panel_meta.get(Path(r["table"]).name) or {})
        x, y, w, h = (float(r[k]) for k in ("x_mm", "y_mm", "w_mm", "h_mm"))
        tab = resolved_map.get(idx)
        if tab is not None:
            used.append(_format_table_ref(tab))
        row_title = meta_row.pop("title", None) or r.get("title")
        title_h = 4.2 if row_title else ((0.4 if r["type"] == "embedding" else 3.2) if r.get("panel") else 0.0)
        if fig_id == "Fig7" and r["type"] == "image":
            title_h = 0.0
        if r.get("panel") and fig_id != "Fig7" and not (fig_id == "Fig4" and r.get("panel") in set("IJKLMN")):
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
            assert isinstance(tab, Path)
            ax.imshow(Image.open(tab), **({"interpolation": "lanczos"} if fig_id in {f"Fig{i}" for i in range(2, 8)} else {}))
            ax.axis("off")
            vec_p = tab.with_suffix(".vec.json")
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
            df = _read_table_ref(tab)
            if r.get("query"):
                df = df.query(r["query"])
            kw = json.loads(r["kwargs"]) if r.get("kwargs") else {}
            kw.update(meta_row)
            masters.get(r["type"])(df, ax=ax, **kw)

    data_dir = fig_dir / "data"
    if fig_id == "Fig7" and (data_dir.is_dir() or curated_dir is not None or bool(xlsx_files)):
        from render_target_stories import render as render_fig7
        render_fig7(
            fig,
            data_dir,
            rows,
            skip_missing_images=skip_missing_images,
            curated_dir=curated_dir,
            xlsx_files=xlsx_files,
            table_reader=_read_table_ref,
            resolve_panel=resolve_panel_table,
        )
    elif fig_id in {f"Fig{i}" for i in range(2, 7)} | {"FigS22"}:
        if (data_dir.is_dir() and any(data_dir.glob("*.tsv"))) or fig_id == "FigS22":
            from refine_main import align
            align(fig, fig_id, data_dir)
        if fig_id == "Fig4" and (data_dir.is_dir() or curated_dir is not None or bool(xlsx_files)):
            from refine_boundary import render as render_fig4_boundary
            fig4_resolved = {
                r["panel"]: resolved_map.get(idx)
                for idx, r in enumerate(rows, start=2)
                if r.get("panel") in {"I", "J", "K", "L", "M", "N"}
            }
            used.extend(render_fig4_boundary(fig, data_dir, rows, resolved_tables=fig4_resolved, table_reader=_read_table_ref))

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
    ap.add_argument("--source-data", type=Path, default=None, help="Path to unpacked Source Data root, curated_panels/, or directory/file of Source_Data_Figure_*.xlsx")
    ap.add_argument("--skip-missing-images", action="store_true", help="Render labeled placeholders for unrendered schematic PNGs")
    ap.add_argument("--dry-run", action="store_true", help="Validate LAYOUT.tsv and table/sheet resolution without rendering")
    args = ap.parse_args(argv)
    for fig_id in args.figures:
        pdf_p, png_p = compose_one(
            fig_id,
            out_dir=args.out_dir,
            dpi=args.dpi,
            source_data=args.source_data,
            skip_missing_images=args.skip_missing_images,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print(f"OK (dry-run): {fig_id}")
        else:
            print(f"OK: {fig_id} -> {pdf_p}, {png_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
