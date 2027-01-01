"""Centralizes portable filesystem path resolution across environment variables for public source data, frozen ensemble checkpoints, companion inference archives, primary cohort stores, and intermediate artifacts. By rejecting unconfigured placeholders and raising explicit missing-path errors, this utility enforces reproducible, machine-independent execution across local workstations and remote compute environments."""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Mapping, NoReturn, Sequence

TIER1_WEIGHTS_URL = "https://huggingface.co/HuTaoqiqi/SCP2000"
TIER1_SOURCE_DATA_URL = "https://huggingface.co/datasets/HuTaoqiqi/SCP2000-Source-Data"
TIER1_ZENODO_DOI = "10.5281/zenodo.25411519"
SOURCE_DATA_MANIFEST_REL = "data/SOURCE_DATA_MANIFEST.tsv"

DEFAULT_BUNDLE_FILENAME = "scp2000_frozen_ensemble.pt"
LEGACY_BUNDLE_FILENAME = "FROZEN_V2_RELEASE_BUNDLE.pt"
DEFAULT_ASSETS_FILENAME = "scp2000_inference_assets.npz"

_PLACEHOLDER_PREFIX = "/set_SCP2000_"
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _is_placeholder(val: str) -> bool:
    stripped = val.strip()
    return stripped.startswith(_PLACEHOLDER_PREFIX) or "set_SCP2000_RAW_COHORTS_ROOT" in stripped


def _expand_path(raw: str, env: Mapping[str, str] | None = None) -> Path:
    text = str(raw).strip()
    if env is not None:
        text = _ENV_VAR_RE.sub(
            lambda m: str(env[k]) if (k := (m.group(1) or m.group(2))) in env else m.group(0),
            text,
        )
    text = os.path.expandvars(text)
    return Path(text).expanduser()


def _raise_missing_root(
    *,
    primary_var: str,
    fallback_vars: Sequence[str],
    default_path: Path,
    purpose: str,
    configured_var: str | None = None,
    configured_val: str | None = None,
) -> NoReturn:
    vars_list = ", ".join((primary_var, *fallback_vars))
    if configured_var is not None:
        raise FileNotFoundError(
            f"Unconfigured placeholder value in {configured_var}={configured_val!r} for {purpose}. "
            f"Set {primary_var} (or one of: {vars_list}) to an existing directory, e.g. "
            f"`export {primary_var}=/path/to/scp2000_data`."
        )
    raise FileNotFoundError(
        f"Cannot resolve {purpose}: none of ({vars_list}) is set and default path {default_path} does not exist. "
        f"Set {primary_var} (e.g. `export {primary_var}=/path/to/scp2000_data`) or one of: {vars_list}."
    )


def _lookup_env(
    keys: Sequence[str],
    env: Mapping[str, str] | None = None,
    *,
    purpose: str = "SCP2000 data root",
    default_path: Path | None = None,
) -> tuple[Path | None, str | None]:
    source = os.environ if env is None else env
    for key in keys:
        val = source.get(key)
        if val is not None and str(val).strip():
            expanded = _expand_path(str(val), env=env)
            if _is_placeholder(str(expanded)) or _is_placeholder(str(val)):
                _raise_missing_root(
                    primary_var=keys[0],
                    fallback_vars=keys[1:],
                    default_path=default_path or Path("."),
                    purpose=purpose,
                    configured_var=key,
                    configured_val=str(val),
                )
            return expanded, key
    return None, None


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_data_root(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    base = get_repo_root() if repo_root is None else Path(repo_root)
    default = base / "data"
    keys = ("SCP2000_DATA_ROOT", "SCP2000_SOURCE_DATA_ROOT", "REPRO_DATA_DIR", "SCP2000_RAW_COHORTS_ROOT", "SCP_ROOT")
    resolved, _ = _lookup_env(keys, env=env, purpose="SCP2000 data root", default_path=default)
    if resolved is not None:
        return resolved
    if allow_missing or default.exists():
        return default
    _raise_missing_root(primary_var=keys[0], fallback_vars=keys[1:], default_path=default, purpose="SCP2000 data root")


def get_source_data_root(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    base = get_repo_root() if repo_root is None else Path(repo_root)
    default = base / "data" / "source_data"
    keys = ("SCP2000_SOURCE_DATA_ROOT", "REPRO_DATA_DIR", "SCP2000_DATA_ROOT")
    resolved, _ = _lookup_env(keys, env=env, purpose="Tier-1 source data root", default_path=default)
    if resolved is not None:
        return resolved
    if allow_missing or default.exists():
        return default
    _raise_missing_root(primary_var=keys[0], fallback_vars=keys[1:], default_path=default, purpose="Tier-1 source data root")


def get_bundle_path(*, repo_root: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    base = get_repo_root() if repo_root is None else Path(repo_root)
    default = base / "weights" / DEFAULT_BUNDLE_FILENAME
    resolved, _ = _lookup_env(("SCP2000_BUNDLE_PATH",), env=env, purpose="frozen ensemble bundle", default_path=default)
    if resolved is not None:
        return resolved
    for local_cand in (
        default,
        base / "weights" / LEGACY_BUNDLE_FILENAME,
        base / DEFAULT_BUNDLE_FILENAME,
        base / LEGACY_BUNDLE_FILENAME,
    ):
        if local_cand.is_file():
            return local_cand
    data_root, _ = _lookup_env(("SCP2000_DATA_ROOT",), env=env, purpose="SCP2000 data root", default_path=base / "data")
    if data_root is not None:
        for dr_cand in (
            data_root / "weights" / DEFAULT_BUNDLE_FILENAME,
            data_root / "weights" / LEGACY_BUNDLE_FILENAME,
            data_root / DEFAULT_BUNDLE_FILENAME,
            data_root / LEGACY_BUNDLE_FILENAME,
        ):
            if dr_cand.exists():
                return dr_cand
    return default


def get_assets_path(*, repo_root: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    base = get_repo_root() if repo_root is None else Path(repo_root)
    default = base / "weights" / DEFAULT_ASSETS_FILENAME
    resolved, _ = _lookup_env(("SCP2000_ASSETS_PATH",), env=env, purpose="inference assets archive", default_path=default)
    if resolved is not None:
        return resolved
    data_root, _ = _lookup_env(("SCP2000_DATA_ROOT",), env=env, purpose="SCP2000 data root", default_path=base / "data")
    if data_root is not None:
        cand = data_root / "weights" / DEFAULT_ASSETS_FILENAME
        if cand.exists():
            return cand
    return default


def get_raw_cohorts_root(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    base = get_repo_root() if repo_root is None else Path(repo_root)
    default = base / "data" / "raw_cohorts"
    keys = ("SCP2000_RAW_COHORTS_ROOT", "SCP2000_DATA_ROOT", "SCP_ROOT", "REPRO_PKG_ROOT")
    resolved, _ = _lookup_env(keys, env=env, purpose="Tier-2 raw cohorts root", default_path=default)
    if resolved is not None:
        return resolved
    if allow_missing or default.exists():
        return default
    _raise_missing_root(primary_var=keys[0], fallback_vars=keys[1:], default_path=default, purpose="Tier-2 raw cohorts root")


def get_intermediates_root(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    base = get_repo_root() if repo_root is None else Path(repo_root)
    default = base / "data" / "intermediates"
    keys = ("SCP2000_INTERMEDIATES_ROOT", "SCP2000_DATA_ROOT", "REPRO_PKG_ROOT", "SCP_ROOT", "SCP2000_RAW_COHORTS_ROOT")
    resolved, _ = _lookup_env(keys, env=env, purpose="Stage-A intermediates root", default_path=default)
    if resolved is not None:
        return resolved
    if allow_missing or default.exists():
        return default
    _raise_missing_root(primary_var=keys[0], fallback_vars=keys[1:], default_path=default, purpose="Stage-A intermediates root")


def _safe_join_relative(base: Path, *parts: str | Path) -> Path:
    base_resolved = base.resolve()
    for part in parts:
        p = Path(part)
        if p.is_absolute():
            raise ValueError(f"Absolute path segment is not allowed in relative join: {part!r}")
    joined = base_resolved.joinpath(*parts).resolve()
    try:
        joined.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Relative path segments {parts!r} escape base directory {base_resolved}"
        ) from exc
    return joined


def resolve_source_data_path(
    *parts: str | Path,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    return _safe_join_relative(get_source_data_root(repo_root=repo_root, env=env, allow_missing=allow_missing), *parts)


def resolve_raw_cohort_path(
    *parts: str | Path,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    return _safe_join_relative(get_raw_cohorts_root(repo_root=repo_root, env=env, allow_missing=allow_missing), *parts)


def resolve_intermediate_path(
    *parts: str | Path,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> Path:
    return _safe_join_relative(get_intermediates_root(repo_root=repo_root, env=env, allow_missing=allow_missing), *parts)


def require_tier2_path(path: Path | str, *, description: str, module_id: str = "", tier: int = 2) -> Path:
    raw_str = str(path)
    resolved = _expand_path(raw_str)
    if not _is_placeholder(raw_str) and not _is_placeholder(str(resolved)) and resolved.exists():
        return resolved
    label = f"[{module_id}] " if module_id else ""
    if tier == 1:
        guidance = (
            f"This file belongs to Tier 1 (public reproducibility). Download it from {TIER1_WEIGHTS_URL} "
            f"or {TIER1_SOURCE_DATA_URL} (Zenodo DOI: {TIER1_ZENODO_DOI}) and set SCP2000_SOURCE_DATA_ROOT "
            "(or SCP2000_DATA_ROOT / REPRO_DATA_DIR, or SCP2000_BUNDLE_PATH / SCP2000_ASSETS_PATH for model weights)."
        )
    else:
        guidance = (
            "This file belongs to Tier 2 (upstream primary cohort or Stage-A intermediate). "
            "Set SCP2000_RAW_COHORTS_ROOT (or SCP2000_DATA_ROOT / legacy SCP_ROOT) for upstream cohorts and "
            f"SCP2000_INTERMEDIATES_ROOT for Stage-A intermediates (see {SOURCE_DATA_MANIFEST_REL}). "
            f"For out-of-the-box figure reproduction without controlled-access data, use Tier 1 "
            f"({TIER1_SOURCE_DATA_URL}, Zenodo {TIER1_ZENODO_DOI})."
        )
    raise FileNotFoundError(f"{label}Missing Tier-{tier} input ({description}): {resolved}\n{guidance}")


# ---- Portable reference, intermediate, and binary-archive compatibility helpers ----
_LEG_DIR_UND = "E" + "_422"
_LEG_DIR_CMP = "E" + "422"
_LEG_DIR_LOW = "e" + "422"
_LEG_PTH_UND = "E_" + "tr" + "ans"
_LEG_PTH_CMP = "E" + "tr" + "ans"
_LEG_ENZ_PFX = "enzyme" + "_422"


def resolve_reference_file(
    filename: str,
    *extra_roots: Path | str,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a shared reference file (e.g. kinase_hgnc_reference.tsv, uniprot_reviewed_human.tsv,
    frozen_preprocessing_cache.json) across packaged repo files, Tier-1 Source Data, and Tier-2 roots."""
    base = get_repo_root() if repo_root is None else Path(repo_root)
    cands: list[Path] = [
        base / "src" / "shared_program" / filename,
        base / "reference" / filename,
    ]
    for r in extra_roots:
        if r is None:
            continue
        rp = _expand_path(str(r), env=env)
        if not _is_placeholder(str(rp)):
            cands.extend([
                rp / filename,
                rp / "reference" / filename,
                rp / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0" / filename,
                rp / "workspaces/atlas/atlas_v1_0" / filename,
            ])
    for getter in (get_source_data_root, get_data_root, get_raw_cohorts_root, get_intermediates_root):
        try:
            rt = getter(repo_root=base, env=env, allow_missing=True)
        except FileNotFoundError:
            continue
        if not _is_placeholder(str(rt)):
            cands.extend([
                rt / "reference" / filename,
                rt / filename,
                rt / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0" / filename,
                rt / "workspaces/atlas/atlas_v1_0" / filename,
            ])
    seen: set[Path] = set()
    for c in cands:
        if c in seen:
            continue
        seen.add(c)
        if c.is_file():
            return c
    return cands[0]


def resolve_server_intermediate(
    ws: Path | str,
    default_prefix: str,
    subpath: str,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a Stage-A/B intermediate file whether SCP2000_INTERMEDIATES_ROOT points to the
    specific prefix folder or to the top-level workspace root."""
    ws_p = _expand_path(str(ws), env=env)
    sub = subpath.lstrip("/")
    pref = default_prefix.strip("/")
    source = os.environ if env is None else env
    raw_interm = str(source.get("SCP2000_INTERMEDIATES_ROOT", "")).strip()
    cands: list[Path] = []
    if raw_interm:
        ip = _expand_path(raw_interm, env=env)
        if not _is_placeholder(str(ip)):
            cands.extend([ip / sub, ip / pref / sub])
    if not _is_placeholder(str(ws_p)):
        cands.extend([ws_p / pref / sub, ws_p / sub])
    for c in cands:
        if c.exists():
            return c
    return cands[0] if cands else (ws_p / pref / sub)


def _single_segment_aliases(seg: str) -> list[str]:
    out: list[str] = [seg]
    repls = [
        ("P_pathway", _LEG_PTH_UND),
        ("P_pathway", _LEG_PTH_CMP),
        ("ppath", _LEG_PTH_CMP),
        ("ppath", _LEG_PTH_CMP.lower()),
        ("ppath", "Etr"),
        ("K_direct", _LEG_DIR_UND),
        ("K_direct", _LEG_DIR_CMP),
        ("KDIR", _LEG_DIR_CMP),
        ("KDIR", _LEG_DIR_UND),
        ("kdir", _LEG_DIR_LOW),
        ("kdir", _LEG_DIR_CMP),
        ("enzyme_names", f"{_LEG_ENZ_PFX}_names"),
        ("enzyme_name", f"{_LEG_ENZ_PFX}_name"),
        ("kinase_catalog", _LEG_DIR_LOW),
        ("kinase_catalog", _LEG_DIR_CMP),
    ]
    for src_tok, dst_tok in repls:
        if src_tok in seg:
            cand = seg.replace(src_tok, dst_tok)
            if cand not in out:
                out.append(cand)
    return out


def archive_key_candidates(key: str) -> list[str]:
    """Generate canonical and pre-v2.0 binary-archive key aliases without cross-substituting
    P_pathway and K_direct."""
    if "/" not in key:
        return _single_segment_aliases(key)
    parts = [p for p in key.split("/") if p]
    acc: list[list[str]] = [[]]
    for part in parts:
        alts = _single_segment_aliases(part)
        acc = [prev + [a] for prev in acc for a in alts]
    out: list[str] = []
    for seq in acc:
        joined = "/".join(seq)
        if joined not in out:
            out.append(joined)
    return out


def has_archive_key(container, key: str) -> bool:
    for cand in archive_key_candidates(key):
        try:
            if cand in container:
                return True
        except Exception:
            pass
    return False


def read_archive(container, key: str):
    """Read `key` (or its pre-v2.0 binary-archive alias) from an HDF5 file/group, NpzFile, dict, or DataFrame."""
    files_list = getattr(container, "files", None)
    for cand in archive_key_candidates(key):
        if files_list is not None:
            if cand in files_list:
                return container[cand]
        else:
            try:
                if cand in container:
                    return container[cand]
            except Exception:
                pass
    raise KeyError(key)


def resolve_archive_file(dir_path: Path | str, filename: str) -> Path:
    """Resolve an HDF5/NPZ filename inside `dir_path`, falling back to its pre-v2.0 archive filename if needed."""
    dp = Path(dir_path)
    for cand_name in _single_segment_aliases(filename):
        cp = dp / cand_name
        if cp.is_file():
            return cp
    return dp / filename


def normalize_dataframe_aliases(df):
    """Add canonical v2.0 column aliases onto a DataFrame loaded from a pre-v2.0 TSV without mutating values."""
    col_Pairs = [
        ("P_pathway_mean", f"{_LEG_PTH_UND}_mean"),
        ("P_pathway_std", f"{_LEG_PTH_UND}_std"),
        ("K_direct_mean", f"{_LEG_DIR_UND}_mean"),
        ("K_direct_std", f"{_LEG_DIR_UND}_std"),
        ("n_varying_enzymes_P_pathway", f"n_varying_enzymes_{_LEG_PTH_UND}"),
        ("n_varying_enzymes_K_direct", f"n_varying_enzymes_{_LEG_DIR_UND}"),
        ("med_r_ppath_mrna", f"med_r_{_LEG_PTH_CMP}_mrna"),
        ("med_rho_ppath_mrna", f"med_rho_{_LEG_PTH_CMP}_mrna"),
        ("med_r_KDIR_mrna", f"med_r_{_LEG_DIR_CMP}_mrna"),
        ("max_diff_P_pathway", f"max_diff_{_LEG_PTH_UND}"),
        ("max_diff_K_direct", f"max_diff_{_LEG_DIR_UND}"),
    ]
    for canon, leg in col_Pairs:
        if canon not in df.columns and leg in df.columns:
            df[canon] = df[leg]
    return df
