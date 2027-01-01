"""Publication figure styling tokens, palette helpers, and table provenance loader.

Reads canonical colors, font sizes, line widths, and millimeter spacing from
style_tokens.json, configures Matplotlib rcParams, resolves reserved method colors,
and loads source data tables while registering an atexit hook that records
USED_TABLES.json. Enforces visual consistency and auditable data-to-figure
provenance across reproducible plotting workflows.
"""
from __future__ import annotations

import atexit as _atexit
from contextlib import contextmanager
import csv as _csv
import datetime as _dt
import glob
import hashlib
import json
import os
from pathlib import Path
import sys as _sys

from matplotlib import font_manager
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
with open(_HERE / "style_tokens.json", encoding="utf-8") as _fh:
    _T = json.load(_fh)

RED, NAVY, TEAL = _T["method"]["SCP2000"], _T["method"]["mRNA"], _T["method"]["MS"]
BASELINES = _T["method"]["baseline"]
PERMUTED = _T["method"]["permuted"]
G1, G2, G3, INK = (_T["grey"][k] for k in ("G1", "G2", "G3", "INK"))
ZEBRA, BAND = _T["background"]["zebra"], _T["background"]["ours_band"]
DIV = _T["diverging"]
SZ = _T["size_pt"]
LW = _T["line_pt"]
# Panel spacing and tag padding in millimeters from style_tokens.json
GAP_H_MM, GAP_V_MM, TAG_PAD_MM = (_T["layout_mm"][k] for k in ("panel_gap_h", "panel_gap_v", "tag_to_content"))
METHOD_COLOURS = {RED, NAVY, TEAL}

# Publication font scaling (5.5 pt floor, 11.0 pt ceiling); set FS_FONT_MODE=raw to bypass scaling
FONT_MODE = os.environ.get("FS_FONT_MODE", "").strip() or "scp"
FONT_SCALE, FONT_MIN, FONT_MAX = 1.3, 5.5, 11.0


def fsz(x: float) -> float:
    """Scale a base font size into the [5.5, 11.0] pt publication range unless FS_FONT_MODE=raw."""
    if FONT_MODE == "raw":
        return float(x)
    return round(min(max(float(x) * FONT_SCALE, FONT_MIN), FONT_MAX), 2)


def apply(out_dir: str | None = None) -> None:
    """Apply SCP2000 rcParams typography, line widths, and register the USED_TABLES.json provenance hook."""
    global _USED_OUT_DIR, _ATEXIT_REGISTERED
    if out_dir is not None:
        _USED_OUT_DIR = out_dir
    if not _ATEXIT_REGISTERED:
        _atexit.register(write_used_tables)
        _ATEXIT_REGISTERED = True
    for f in (glob.glob(os.path.join(_T["font"]["ttf_dir"], "SCPSans-*.ttf")) if _T["font"].get("ttf_dir") else []):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        # Use per-glyph fallback for exponents and subscripts missing in Arial.
        "font.family": ["sans-serif", "DejaVu Sans"],
        "font.sans-serif": [_T["font"]["family"], "Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": SZ["tick"],
        "axes.titlesize": SZ["title"],
        "axes.titleweight": "bold",
        "axes.labelsize": SZ["label"],
        "xtick.labelsize": SZ["tick"],
        "ytick.labelsize": SZ["tick"],
        "legend.fontsize": SZ["tick"],
        "axes.linewidth": LW["axis"],
        "xtick.major.width": LW["axis"],
        "ytick.major.width": LW["axis"],
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "lines.linewidth": LW["data"],
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def method_cols(methods, ours: str = "SCP2000") -> dict[str, str]:
    """Map method names to canonical colors (SCP2000 red, mRNA navy, measured MS/protein teal, baselines ramp)."""
    out, used_m, used_p, rest = {}, False, False, []
    for m in dict.fromkeys(methods):
        low = m.lower()
        if m == ours:
            out[m] = RED
        elif "mrna" in low and not used_m:
            out[m] = NAVY
            used_m = True
        elif any(k in low for k in ("protein", "measured", "mass spec", " ms")) or low == "ms":
            if not used_p:
                out[m] = TEAL
                used_p = True
            else:
                rest.append(m)
        else:
            rest.append(m)
    for i, m in enumerate(rest):
        out[m] = BASELINES[min(i, len(BASELINES) - 1)]
    return out


def panel_tag(ax, letter: str, x: float = -0.08, y: float = 1.04) -> None:
    """Draw a bold panel tag in axes-relative coordinates."""
    ax.text(x, y, letter.lower(), transform=ax.transAxes, fontsize=SZ["tag"], fontweight="bold",
            color=INK, va="bottom", ha="left")


def check_category_palette(colours) -> list[str]:
    """Return any categorical colors that collide with reserved method colors (SCP2000, mRNA, MS)."""
    reserved = {x.upper() for x in METHOD_COLOURS}
    return [c for c in colours if str(c).upper() in reserved]


def category16(n: int | None = None) -> list[str]:
    """Return the 16-color categorical palette (disjoint from method colors), optionally sliced to n entries."""
    c = list(_T["category16"])
    return c if n is None else c[:n]


def diverging_vivid(name: str = "fs_div_vivid"):
    """Construct the vivid blue-white-red diverging LinearSegmentedColormap."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, _T["diverging_vivid"])


# ---- Source Data PANELS.tsv registry and SHA-256 provenance tracking ----
PANELS_TSV = str(_REPO_ROOT / "PANELS.tsv")
_USED_TABLES: dict[str, dict[str, str]] = {}
_USED_OUT_DIR: str | None = None
_ATEXIT_REGISTERED = False


@contextmanager
def capture_sources():
    """Isolate per-figure provenance from standalone scripts' exit hook."""
    global _USED_TABLES, _USED_OUT_DIR
    old_tables, old_dir = _USED_TABLES, _USED_OUT_DIR
    _USED_TABLES, _USED_OUT_DIR = {}, None
    try:
        yield _USED_TABLES
    finally:
        _USED_TABLES, _USED_OUT_DIR = old_tables, old_dir


def _strip_data_root_token(raw_str: str) -> str | None:
    """Strip an unexpanded leading ${SCP2000_DATA_ROOT} or $SCP2000_DATA_ROOT prefix if present."""
    s = raw_str.strip()
    for prefix in ("${SCP2000_DATA_ROOT}/", "$SCP2000_DATA_ROOT/", "${SCP2000_DATA_ROOT}", "$SCP2000_DATA_ROOT"):
        if s.startswith(prefix):
            return s[len(prefix):].lstrip("/\\")
    return None


def _resolve_panels_tsv() -> Path:
    """Resolve PANELS.tsv from FS_PANELS_TSV, configured data roots, repository root, or working directory."""
    env_tsv = os.path.expandvars(os.environ.get("FS_PANELS_TSV", "").strip())
    if env_tsv:
        return Path(env_tsv).expanduser().resolve()
    for env_key in ("FS_PANELS_ROOT", "SCP2000_SOURCE_DATA_ROOT", "REPRO_DATA_DIR"):
        env_root = os.path.expandvars(os.environ.get(env_key, "").strip())
        if env_root:
            root_p = Path(env_root).expanduser().resolve()
            cand = root_p / "PANELS.tsv"
            if cand.is_file():
                return cand
    for cand in (
        _REPO_ROOT / "PANELS.tsv",
        Path.cwd() / "PANELS.tsv",
        Path(os.path.expandvars(PANELS_TSV)),
    ):
        if cand.is_file():
            return cand.resolve()
    return (_REPO_ROOT / "PANELS.tsv").resolve()


_SHA256_DIR_INDEX: dict[Path, dict[str, Path]] = {}


def _index_dir_by_sha256(sdir: Path) -> dict[str, Path]:
    resolved_dir = sdir.resolve()
    if resolved_dir not in _SHA256_DIR_INDEX:
        idx: dict[str, Path] = {}
        if resolved_dir.is_dir():
            for fp in sorted(resolved_dir.iterdir()):
                if fp.is_file() and fp.suffix.lower() in (".tsv", ".csv", ".txt", ".xlsx"):
                    h = hashlib.sha256()
                    with open(fp, "rb") as fh:
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                    idx.setdefault(h.hexdigest().lower(), fp)
        _SHA256_DIR_INDEX[resolved_dir] = idx
    return _SHA256_DIR_INDEX[resolved_dir]


def _resolve_registered_data_file(
    raw_fpath: str,
    panels_tsv_path: Path,
    *,
    figure: str = "",
    data_filename: str = "",
    panel_id: str = "",
    expected_sha256: str = "",
) -> Path:
    """Resolve a PANELS.tsv current_file entry across Source Data roots, curated_panels/, CWD, and repo root."""
    raw_str = str(raw_fpath).strip()
    token_rel = _strip_data_root_token(raw_str)
    expanded = os.path.expandvars(raw_str).strip()
    stripped_unexpanded = _strip_data_root_token(expanded)
    if stripped_unexpanded is not None:
        expanded = stripped_unexpanded
    p = Path(expanded).expanduser()
    if p.is_file():
        return p

    roots: list[Path] = []
    seen_roots: set[Path] = set()
    for env_key in ("SCP2000_SOURCE_DATA_ROOT", "REPRO_DATA_DIR", "FS_PANELS_ROOT", "SCP2000_DATA_ROOT", "SCP2000_RAW_COHORTS_ROOT", "SCP_ROOT"):
        val = os.path.expandvars(os.environ.get(env_key, "").strip())
        if val:
            rp = Path(val).expanduser().resolve()
            if rp not in seen_roots:
                seen_roots.add(rp)
                roots.append(rp)
    for extra in (Path.cwd().resolve(), _REPO_ROOT.resolve(), panels_tsv_path.parent.resolve()):
        if extra not in seen_roots:
            seen_roots.add(extra)
            roots.append(extra)

    rel_candidates: list[Path] = []
    if not p.is_absolute():
        rel_candidates.append(p)
    if token_rel:
        tp = Path(token_rel)
        if not tp.is_absolute() and tp not in rel_candidates:
            rel_candidates.append(tp)

    for rt in roots:
        for rel_p in rel_candidates:
            cand = Path(os.path.expandvars(str(rt / rel_p)))
            if cand.is_file():
                return cand

    # Fallback: resolve against unpacked dataset_staging/curated_panels/ layout
    fig_tag = (figure or os.environ.get("FS_FIG", "")).strip()
    basenames: list[str] = []
    for bn in (
        p.name,
        data_filename.strip() if data_filename else "",
        f"{panel_id}{p.suffix}" if panel_id and p.suffix else "",
    ):
        if bn and bn not in basenames:
            basenames.append(bn)

    exp_sha_norm = str(expected_sha256 or "").strip().lower()
    if exp_sha_norm.startswith("sha256:"):
        exp_sha_norm = exp_sha_norm[len("sha256:"):].strip()

    def _matches_exp_sha(fp: Path) -> bool:
        if not exp_sha_norm:
            return True
        digest = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
        return (digest == exp_sha_norm) if len(exp_sha_norm) == 64 else digest.startswith(exp_sha_norm)

    unverified_hit: Path | None = None
    for rt in roots:
        search_dirs = [rt / "registered_panels", rt / "curated_panels"]
        if rt.name in ("curated_panels", "registered_panels"):
            search_dirs.insert(0, rt)
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            for bn in basenames:
                for cand in (
                    [sdir / bn, sdir / f"{fig_tag}_{bn}"]
                    if (fig_tag and not bn.startswith(f"{fig_tag}_"))
                    else [sdir / bn]
                ):
                    if cand.is_file():
                        if _matches_exp_sha(cand):
                            return cand
                        if unverified_hit is None:
                            unverified_hit = cand
        supp_dir = rt / "supplementary_tables"
        if supp_dir.is_dir():
            for bn in basenames:
                cand_s = supp_dir / bn
                if cand_s.is_file():
                    return cand_s

    exp_sha = str(expected_sha256 or "").strip().lower()
    if exp_sha.startswith("sha256:"):
        exp_sha = exp_sha[len("sha256:"):].strip()
    if exp_sha:
        for rt in roots:
            for sub_name in ("curated_panels", "registered_panels", "supplementary_tables", ""):
                sdir = (rt / sub_name) if sub_name else rt
                if not sdir.is_dir():
                    continue
                sha_idx = _index_dir_by_sha256(sdir)
                if len(exp_sha) == 64 and exp_sha in sha_idx:
                    return sha_idx[exp_sha]
                if len(exp_sha) < 64:
                    for digest, fp in sha_idx.items():
                        if digest.startswith(exp_sha):
                            return fp
    return unverified_hit if unverified_hit is not None else p


def _load_panels_registry(prefer_figure: str | None = None) -> tuple[dict[str, dict[str, str]], Path]:
    """Load active-first PANELS.tsv registry entries without letting retired rows overwrite active IDs."""
    panels_path = _resolve_panels_tsv()
    if not panels_path.is_file():
        raise FileNotFoundError(
            f"PANELS.tsv not found at {panels_path}. Unpack the Source Data archive into {_REPO_ROOT} "
            "or set FS_PANELS_ROOT / FS_PANELS_TSV."
        )
    reg: dict[str, dict[str, str]] = {}
    with open(panels_path, encoding="utf-8") as fh:
        for r in _csv.DictReader(fh, delimiter="\t"):
            pid = r.get("panel_id")
            if not pid:
                continue
            cur = reg.get(pid)
            if cur is None:
                reg[pid] = r
            else:
                cur_act = cur.get("status") == "active"
                new_act = r.get("status") == "active"
                if new_act and not cur_act:
                    reg[pid] = r
                elif new_act and cur_act and prefer_figure and r.get("figure") == prefer_figure:
                    reg[pid] = r
    return reg, panels_path


def _verify_file_sha256(fpath: Path, expected_digest: str, panel_id: str) -> None:
    exp = str(expected_digest or "").strip().lower()
    if exp.startswith("sha256:"):
        exp = exp[len("sha256:"):].strip()
    if not exp:
        return
    h = hashlib.sha256()
    with open(fpath, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    matched = (actual == exp) if len(exp) == 64 else actual.startswith(exp)
    if not matched:
        shown = actual if len(exp) == 64 else actual[:max(len(exp), 16)]
        raise RuntimeError(
            f"fs.table: SHA-256 mismatch for {panel_id!r}: expected {exp!r}, "
            f"got {shown!r} ({fpath})"
        )


def table(panel_id: str, as_df: bool = True, verify_sha: bool = True):
    """Load an active panel table from PANELS.tsv, verify its SHA-256 digest, and record provenance."""
    reg, panels_path = _load_panels_registry(prefer_figure=os.environ.get("FS_FIG", "").strip() or None)
    if panel_id not in reg:
        raise KeyError(f"fs.table: panel_id {panel_id!r} is not registered in {panels_path}")
    row = reg[panel_id]
    if row.get("status") != "active":
        raise RuntimeError(
            f"fs.table: panel_id {panel_id!r} is not active (status={row.get('status')!r}, "
            f"reason={row.get('retired_reason')!r}, superseded_by={row.get('superseded_by')!r})"
        )
    resolved = _resolve_registered_data_file(
        row["current_file"],
        panels_path,
        figure=row.get("figure", ""),
        data_filename=row.get("data_filename", ""),
        panel_id=panel_id,
        expected_sha256=row.get("sha256", ""),
    )
    if not resolved.is_file():
        raise FileNotFoundError(
            f"fs.table: data file for panel_id {panel_id!r} not found at {resolved} "
            f"(registered path: {row['current_file']!r})"
        )
    if verify_sha and row.get("sha256"):
        _verify_file_sha256(resolved, row["sha256"], panel_id)
    fpath_str = str(resolved)
    _USED_TABLES[panel_id] = {
        "version": row.get("version", ""),
        "sha256": row.get("sha256", ""),
        "file": fpath_str,
        "figure": row.get("figure", ""),
    }
    if not as_df:
        return fpath_str
    import pandas as pd
    return pd.read_csv(resolved, sep="\t")


def path(panel_id: str, verify_sha: bool = True) -> str:
    """Resolve the verified file path for an active PANELS.tsv entry without parsing as a DataFrame."""
    return table(panel_id, as_df=False, verify_sha=verify_sha)


def write_used_tables(out_dir: str | None = None) -> str | None:
    """Write USED_TABLES.json recording all panel IDs and SHA-256 digests consumed during script execution."""
    if not _USED_TABLES:
        return None
    target_dir = out_dir or _USED_OUT_DIR or (os.environ.get("FS_OUT_DIR", "").strip() or None)
    if not target_dir:
        main_mod = _sys.modules.get("__main__")
        main_file = getattr(main_mod, "__file__", None)
        if main_file:
            cand = os.path.join(os.path.dirname(os.path.abspath(main_file)), "out")
            if os.path.isdir(cand):
                target_dir = cand
    if not target_dir:
        return None
    os.makedirs(target_dir, exist_ok=True)
    out_p = os.path.join(target_dir, "USED_TABLES.json")
    payload = {
        "updated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": getattr(_sys.modules.get("__main__"), "__file__", ""),
        "tables": dict(sorted(_USED_TABLES.items())),
    }
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return out_p


# ---- Benchmark method color-ramp helpers (SCP2000 highlighted in dark accent) ----
def _hex2rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


_BR = _T["benchmark_ramp"]
BENCH_ORDER = _BR["order"]
_ALIAS = {a.lower(): m for m, al in _BR["aliases"].items() for a in al + [m]}


def bench_name(label: str) -> str:
    """Normalize a benchmark method alias to its canonical name in style_tokens.json benchmark_ramp."""
    key = str(label).strip().lower()
    if key in _ALIAS:
        return _ALIAS[key]
    raise KeyError(f"fs.bench_name: unknown benchmark method label {label!r}")


def bench_sort(labels):
    """Sort benchmark method labels according to the canonical BENCH_ORDER sequence."""
    return sorted(labels, key=lambda l: BENCH_ORDER.index(bench_name(l)))


def _ramp(stops: list[str], f: float) -> str:
    """Linearly interpolate a hex color along `stops` for normalized position `f` in [0, 1]."""
    if len(stops) == 1:
        return stops[0]
    x = f * (len(stops) - 1)
    k = min(int(x), len(stops) - 2)
    t = x - k
    a, b = _hex2rgb(stops[k]), _hex2rgb(stops[k + 1])
    return "#%02X%02X%02X" % tuple(round(a[c] + (b[c] - a[c]) * t) for c in range(3))


def bench_stops(fig: str | None = None):
    """Return the configured benchmark color-ramp stops for the given figure ID (or FS_FIG)."""
    fig = fig or os.environ.get("FS_FIG", "").strip()
    return _BR["palettes"][_BR["figure_palette"].get(fig, _BR["default_palette"])]


def bench_cols(labels, fig: str | None = None) -> dict[str, str]:
    """Assign interpolated ramp colors to baseline methods while highlighting SCP2000 in the dark accent."""
    stops = bench_stops(fig)
    floor = None
    if isinstance(stops, dict):
        floor, stops = stops.get("floor"), stops["stops"]
    base = [x for x in bench_sort(dict.fromkeys(labels)) if bench_name(x) != "SCP2000"]
    out: dict[str, str] = {}
    if floor:
        rna = [x for x in base if bench_name(x) in _BR.get("rna_only", [])]
        floor_list = [floor] if isinstance(floor, str) else list(floor)
        out.update({x: _ramp(floor_list, i / max(len(rna) - 1, 1)) for i, x in enumerate(rna)})
        base = [x for x in base if x not in out]
    out.update({x: _ramp(stops, i / max(len(base) - 1, 1)) for i, x in enumerate(base)})
    for x in labels:
        if bench_name(x) == "SCP2000":
            out[x] = _BR["dark"]
    return {x: out[x] for x in labels}
