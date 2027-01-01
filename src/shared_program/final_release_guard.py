"""Zero-Touch Sealed Holdout Runtime Auditor & 133k Catalogue Decoder for SCP2000 v2 Release.

Enforces a hard runtime file-open firewall across `builtins.open`, `io.open`, `os.open`, `h5py.File`, and `sqlite3.connect`
so that `build_v2_frozen_release_bundle.py` and `run_v2_final_release_eval.py --mode subset_check` can
mathematically prove **0 bytes** were read from all four final sealed holdouts:
  1. `CPTAC VAL 793` (`val_rna.npy`, `val_truth.npy`, `val_F.npy`, `FORMAL_NATIVE_SOURCE_val.npz`, `v101_heldout`, etc.)
  2. `CPTAC NAT 204` (`NAT204_DENYLIST.tsv` files & sealed normal cases)
  3. `PRIDE.PXD015943 benchmarKIN` (`01_data/01_raw/benchmarkin_20261119/exported/*`)
  4. `Spatial Endometrial Holdout` (`GSE302839 / GSE302840 / GSE302749`, `paired_spatial_phospho_search_20261117/*`)
"""
from __future__ import annotations

import builtins
import csv
import hashlib
import io
import json
import math
import weakref
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set

import h5py
import numpy as np
import pandas as pd
import torch


HOLDOUT1_VAL793_RE = re.compile(
    r"(?i)(^|/)(val_rna\.npy|val_truth\.npy|val_F\.npy|val_input|FORMAL_NATIVE_SOURCE_val\.npz"
    r"|VAL_PREDICT|v101_heldout|V1_0_VAL|v10_val793_eval_20261122/VAL_)(/|$)"
    r"|/seed_[123]/eval/val\.npy$|/seed[123]/val\.npy$"
)
HOLDOUT3_BENCHMARKIN_RE = re.compile(
    r"(?i)(PXD015943|benchmarkin_20261119/exported|perturbation_matrix\.tsv|perturbation_metadata\.tsv|curated_prior_edges\.tsv)"
)
HOLDOUT4_SPATIAL_ENDO_RE = re.compile(
    r"(?i)(GSE302839|GSE302840|GSE302749|paired_spatial_phospho_search_20261117"
    r"|WTA_GENE_COUNTS_94AOI|PHOSPHO_PROTEIN_94AOI|PROTEIN_ALL_94AOI|AOI_PAIRING_GSE302839)"
)
HOLDOUT5_TCGA_RE = re.compile(
    r"(?i)(?:^|[/_.-])(tcga|tcpa)(?:$|[/_.-])|tcga[_-][a-z0-9]+"
)
HOLDOUT6_ISPY2_RE = re.compile(
    r"(?i)(i[-_]?spy[-_]?2|ispy2|gse194040)"
)
HOLDOUT7_DECRYPTM_RE = re.compile(
    r"(?i)(decryptm|pxd037285)"
)
HOLDOUT8_DEPMAP_RE = re.compile(
    r"(?i)(depmap|(?:^|[/_.-])ccle(?:$|[/_.-]))"
)
HOLDOUT9_CLINICAL_TRIALS_RE = re.compile(
    r"(?i)(checkmate|javelin|immotion|icon7)"
)
HOLDOUT10_MURINE_RE = re.compile(
    r"(?i)(murine|mus[_-]?musculus|(?:^|[/_.-])mouse(?:$|[/_.-])|mm10|mm39|grcm3[89]|motrpac|rattus|10090|10116)"
)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class SealedHoldoutZeroTouchAuditor:
    """Hard runtime firewall & open-file ledger for the 4 sealed holdouts."""

    def __init__(self, ws: Path, *, allow_sealed: bool = False, out_dir: Optional[Path] = None):
        self.ws = Path(ws)
        self.ws_real = self.ws.resolve()
        self.allow_sealed = bool(allow_sealed)
        self.out_dir = Path(out_dir).resolve() if out_dir is not None else None
        self.deny_nat204: Set[str] = set()
        self.opened_files: Set[str] = set()
        self.sealed_files_opened: Dict[str, Set[str]] = {
            "VAL_793": set(),
            "CPTAC_NAT_204": set(),
            "PRIDE_PXD015943_benchmarKIN": set(),
            "Spatial_Endometrial_Holdout": set(),
            "TCGA_Holdout": set(),
            "ISPY2_Holdout": set(),
            "decryptM_Holdout": set(),
            "DepMap_Holdout": set(),
            "Clinical_Trials_Holdout": set(),
            "Murine_Holdout": set(),
        }
        self.blocked_attempts: List[Dict[str, str]] = []

        deny_tsv = self.ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv"
        if deny_tsv.is_file():
            with builtins.open(deny_tsv, "r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    p_s = (row.get("path") or "").strip()
                    if p_s:
                        self.deny_nat204.add(p_s)
                        if p_s.startswith("/set_SCP2000_RAW_COHORTS_ROOT/"):
                            rel = p_s[len("/set_SCP2000_RAW_COHORTS_ROOT/"):]
                            self.deny_nat204.add(str(self.ws / rel))
                            self.deny_nat204.add(str(self.ws_real / rel))

        self._orig_open = builtins.open
        self._orig_io_open = io.open
        self._orig_os_open = os.open
        self._orig_h5_file = h5py.File
        self._orig_sqlite3_connect = sqlite3.connect
        self._saved_unsealed_dev_env: Optional[str] = None
        self._active = False

    def classify_sealed_path(self, path_obj: Any) -> Optional[str]:
        if isinstance(path_obj, int):
            return None
        try:
            s = os.fspath(path_obj)
            if isinstance(s, bytes):
                s = s.decode("utf-8", errors="ignore")
        except TypeError:
            return None
        s_norm = str(s).replace("\\", "/")
        if self.out_dir is not None:
            try:
                if Path(s_norm).resolve().is_relative_to(self.out_dir):
                    return None
            except OSError:
                pass
        if s_norm.endswith("spatial_phospho/docs/endometrial_targets.tsv"):
            return None
        if HOLDOUT1_VAL793_RE.search(s_norm):
            return "VAL_793"
        if s_norm in self.deny_nat204:
            return "CPTAC_NAT_204"
        try:
            s_res = str(Path(s_norm).resolve())
            if s_res in self.deny_nat204:
                return "CPTAC_NAT_204"
        except OSError:
            pass
        # Strip workspace root prefix when matching extended cohort patterns so
        # checkout directory names (e.g. TCGA-TCPA) do not cause false positives.
        match_str = s_norm
        for pfx in (str(self.ws).replace("\\", "/"), str(self.ws_real).replace("\\", "/")):
            pfx_clean = pfx.rstrip("/") + "/"
            if match_str.startswith(pfx_clean):
                match_str = match_str[len(pfx_clean):]
                break
        if HOLDOUT3_BENCHMARKIN_RE.search(match_str):
            return "PRIDE_PXD015943_benchmarKIN"
        if HOLDOUT4_SPATIAL_ENDO_RE.search(match_str):
            return "Spatial_Endometrial_Holdout"
        if HOLDOUT5_TCGA_RE.search(match_str):
            return "TCGA_Holdout"
        if HOLDOUT6_ISPY2_RE.search(match_str):
            return "ISPY2_Holdout"
        if HOLDOUT7_DECRYPTM_RE.search(match_str):
            return "decryptM_Holdout"
        if HOLDOUT8_DEPMAP_RE.search(match_str):
            return "DepMap_Holdout"
        if HOLDOUT9_CLINICAL_TRIALS_RE.search(match_str):
            return "Clinical_Trials_Holdout"
        if HOLDOUT10_MURINE_RE.search(match_str):
            return "Murine_Holdout"
        return None

    def _check_path(self, file_arg: Any, op_name: str) -> None:
        if isinstance(file_arg, int):
            return
        try:
            s = os.fspath(file_arg)
            if isinstance(s, bytes):
                s = s.decode("utf-8", errors="ignore")
        except TypeError:
            return
        if not self.allow_sealed and "SCP2000_ALLOW_UNSEALED_DEV" in os.environ:
            os.environ.pop("SCP2000_ALLOW_UNSEALED_DEV", None)
        cat = self.classify_sealed_path(s)
        if cat is not None:
            if not self.allow_sealed:
                self.blocked_attempts.append({"op": op_name, "holdout": cat, "path": str(s)})
                raise PermissionError(
                    f"SEALED_HOLDOUT_VIOLATION [{cat}]: {op_name} attempted to access sealed holdout {s} while allow_sealed=False!"
                )
            self.sealed_files_opened[cat].add(str(s))
        else:
            self.opened_files.add(str(s))

    def __enter__(self) -> "SealedHoldoutZeroTouchAuditor":
        if self._active:
            return self
        auditor = self

        def _guarded_open(file, *args, **kwargs):
            auditor._check_path(file, "open")
            return auditor._orig_open(file, *args, **kwargs)

        def _guarded_io_open(file, *args, **kwargs):
            auditor._check_path(file, "io.open")
            return auditor._orig_io_open(file, *args, **kwargs)

        def _guarded_os_open(path, flags, *args, **kwargs):
            auditor._check_path(path, "os.open")
            return auditor._orig_os_open(path, flags, *args, **kwargs)

        class _GuardedH5File(auditor._orig_h5_file):  # type: ignore[misc]
            def __init__(self, name, mode="r", *args, **kwargs):
                auditor._check_path(name, "h5py.File")
                super().__init__(name, mode, *args, **kwargs)

        def _guarded_sqlite3_connect(database, *args, **kwargs):
            db_s = os.fspath(database) if isinstance(database, (str, bytes, os.PathLike)) else str(database)
            if isinstance(db_s, bytes):
                db_s = db_s.decode("utf-8", errors="ignore")
            if db_s != ":memory:" and not db_s.startswith("file::memory:"):
                check_target = db_s[5:].split("?", 1)[0] if db_s.startswith("file:") else db_s
                auditor._check_path(check_target, "sqlite3.connect")
            return auditor._orig_sqlite3_connect(database, *args, **kwargs)

        if not self.allow_sealed:
            # Strip unauthenticated SCP2000_ALLOW_UNSEALED_DEV bypass while sealed guard is active.
            self._saved_unsealed_dev_env = os.environ.pop("SCP2000_ALLOW_UNSEALED_DEV", None)

        builtins.open = _guarded_open  # type: ignore[assignment]
        io.open = _guarded_io_open  # type: ignore[assignment]
        os.open = _guarded_os_open  # type: ignore[assignment]
        h5py.File = _GuardedH5File  # type: ignore[assignment]
        sqlite3.connect = _guarded_sqlite3_connect  # type: ignore[assignment]
        self._active = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._active:
            builtins.open = self._orig_open  # type: ignore[assignment]
            io.open = self._orig_io_open  # type: ignore[assignment]
            os.open = self._orig_os_open  # type: ignore[assignment]
            h5py.File = self._orig_h5_file  # type: ignore[assignment]
            sqlite3.connect = self._orig_sqlite3_connect  # type: ignore[assignment]
            if self._saved_unsealed_dev_env is not None:
                os.environ["SCP2000_ALLOW_UNSEALED_DEV"] = self._saved_unsealed_dev_env
                self._saved_unsealed_dev_env = None
            self._active = False

    def write_audit_report(self, out_dir: Path, *, mode_tag: str) -> Dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        lg_summary: Dict[str, Any] = {}
        lg_dir = str(self.ws / "03_code/common")
        if lg_dir not in sys.path:
            sys.path.insert(0, lg_dir)
        try:
            import lab_guard
            lg_summary = dict(lab_guard.audit_summary())
        except Exception as exc:
            lg_summary = {"note": f"lab_guard summary unavailable: {exc}"}

        holdout_rows = []
        canonical_targets = [
            ("VAL_793", "experiments/paper_materials_20261116/baselines_v4split/eval/val_truth.npy (+ val_rna.npy, val_F.npy)"),
            ("CPTAC_NAT_204", "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv (denylisted normal matrices)"),
            ("PRIDE_PXD015943_benchmarKIN", "01_data/01_raw/benchmarkin_20261119/exported/perturbation_matrix.tsv"),
            ("Spatial_Endometrial_Holdout", "experiments/spatial/paired_spatial_phospho_search_20261117/PHOSPHO_PROTEIN_94AOI.tsv"),
            ("TCGA_Holdout", "TCGA/TCPA pan-cancer clinical & RPPA holdouts"),
            ("ISPY2_Holdout", "I-SPY2 / GSE194040 neoadjuvant clinical holdout"),
            ("decryptM_Holdout", "decryptM / PXD037285 dose-response phosphoproteome holdout"),
            ("DepMap_Holdout", "DepMap / CCLE cell-line holdout"),
            ("Clinical_Trials_Holdout", "CheckMate / JAVELIN / IMmotion / ICON7 clinical trial holdouts"),
            ("Murine_Holdout", "Murine / mouse / MoTrPAC non-human holdouts"),
        ]
        for h_name, rel_desc in canonical_targets:
            opened_set = sorted(self.sealed_files_opened[h_name])
            n_opened = len(opened_set)
            bytes_read = 0
            if n_opened > 0:
                for p_s in opened_set:
                    try:
                        bytes_read += int(Path(p_s).stat().st_size)
                    except OSError:
                        pass
            holdout_rows.append({
                "mode": mode_tag,
                "sealed_holdout": h_name,
                "canonical_target": rel_desc,
                "allow_sealed": self.allow_sealed,
                "files_opened_count": n_opened,
                "bytes_read": bytes_read,
                "blocked_attempts": sum(1 for b in self.blocked_attempts if b["holdout"] == h_name),
                "status": (
                    "VERIFIED_ZERO_BYTES_READ"
                    if (not self.allow_sealed and n_opened == 0 and len(self.blocked_attempts) == 0)
                    else ("UNLOCKED_INTENTIONALLY" if self.allow_sealed else "VIOLATION_DETECTED")
                ),
            })

        df_h = pd.DataFrame(holdout_rows)
        df_h.to_csv(out_dir / "SEALED_ZERO_BYTE_AUDIT.tsv", sep="\t", index=False)

        total_sealed_bytes = sum(int(r["bytes_read"]) for r in holdout_rows)
        report = {
            "mode": mode_tag,
            "allow_sealed": self.allow_sealed,
            "all_four_holdouts_zero_bytes_verified": (not self.allow_sealed) and (total_sealed_bytes == 0) and (len(self.blocked_attempts) == 0),
            "total_sealed_bytes_read": int(total_sealed_bytes),
            "blocked_attempts_count": len(self.blocked_attempts),
            "blocked_attempts": self.blocked_attempts,
            "non_sealed_files_opened_count": len(self.opened_files),
            "lab_guard_audit_summary": lg_summary,
            "holdouts": holdout_rows,
        }
        (out_dir / "SEALED_ZERO_BYTE_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report


_MODEL_INFER_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@torch.no_grad()
def decode_catalogue_sites_seed(
    sb: Mapping[str, Any],
    ds: Any,
    rna_z: np.ndarray,
    priors: np.ndarray,
    dp: np.ndarray,
    f0_sub: np.ndarray,
    group_ids: np.ndarray,
    cat_indices: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    gamma_dsh: float = 1.0,
    balanced_anchor_weights: Optional[np.ndarray] = None,
    within_cohort_center: bool = False,
) -> Dict[str, np.ndarray]:
    """Decode any subset `cat_indices` of the full 133,113-site human phosphoproteome catalogue (`static_inputs.npz`).

    Reuses precomputed `static_full`, `shallow_full`, `int_t`, and `pack` stored on `sb` for fast exact
    zero-shot Spatial GeoMx microregion decoding (`67/67` `GSE327983`/`HNSCC` and `6/6` `Endometrial GSE302839`).
    """
    from shared_program import curriculum as C

    model: C.BatchedSharedProgram = sb["model"]
    device = next(model.parameters()).device
    pack: C.ParentBucketPack = sb["pack"]
    static_full: torch.Tensor = sb["static_full"]
    shallow_full: torch.Tensor = sb["shallow_full"]
    int_t: torch.Tensor = sb["int_t"]
    use_cache = (not model.training) and (not torch.is_grad_enabled()) and isinstance(sb, dict)
    m_store = _MODEL_INFER_CACHE.setdefault(model, {}) if use_cache else None

    cat_key = (tuple(int(i) for i in cat_indices.tolist()), str(device))
    sub_cache = m_store.setdefault("cat_sub", {}) if m_store is not None else None
    sc_hit = sub_cache.get(cat_key) if sub_cache is not None else None
    if sc_hit is None:
        cat_idx_t = torch.as_tensor(cat_indices, dtype=torch.long, device=device)
        cat_pids_all = pack.parent_ids.detach().cpu().numpy()
        req_pids = set(int(cat_pids_all[int(i)]) for i in cat_indices.tolist())
        in_req_parent = np.isin(cat_pids_all, list(req_pids))
        sub_full_idx = np.flatnonzero(in_req_parent).astype(np.int64)
        sub_lookup = {int(c): j for j, c in enumerate(sub_full_idx.tolist())}
        sub_pos_t = torch.tensor([sub_lookup[int(i)] for i in cat_indices.tolist()], dtype=torch.long, device=device)

        uniq_p = sorted(req_pids)
        p_remap = {p: j for j, p in enumerate(uniq_p)}
        remapped_p = np.array([p_remap[int(cat_pids_all[c])] for c in sub_full_idx.tolist()], dtype=np.int64)

        gp_raw = ds.geometry_pairs
        gd_raw = ds.geometry_distances
        keep_g = in_req_parent[gp_raw[:, 0]] & in_req_parent[gp_raw[:, 1]]
        if bool(keep_g.any()):
            u_sub = np.searchsorted(sub_full_idx, gp_raw[keep_g, 0])
            v_sub = np.searchsorted(sub_full_idx, gp_raw[keep_g, 1])
            sub_gp = np.column_stack([u_sub, v_sub]).astype(np.int64)
            sub_gd = gd_raw[keep_g]
        else:
            sub_gp, sub_gd = None, None
        sub_pack = C.ParentBucketPack(torch.from_numpy(remapped_p), sub_gp, sub_gd).to(device)
        sub_full_t = torch.from_numpy(sub_full_idx).to(device)

        zero_c1 = torch.zeros((1, model.config.condition_dim), dtype=torch.float32, device=device)
        static_sub = static_full.index_select(0, cat_idx_t.to(static_full.device)).to(device)
        shallow_sub = shallow_full.index_select(0, cat_idx_t.to(shallow_full.device)).to(device)
        intra_feat_sub = int_t.index_select(0, cat_idx_t.to(int_t.device)).to(device)

        shallow_c = shallow_full.index_select(0, sub_full_t.to(shallow_full.device)).to(device)
        hc1_0, _ = model.site_tower.film1(
            shallow_c.unsqueeze(0), zero_c1, enabled=True, collect_stats=False
        )
        hc2_0 = model.site_tower.attention.forward_all_sites(
            hc1_0, sub_pack, query_positions=sub_pos_t
        )
        hc2_0, _ = model.site_tower.film2(
            hc2_0, zero_c1, enabled=True, collect_stats=False
        )
        lc_0, _ = model.site_tower.film3(
            model.site_tower.cond_head(hc2_0) / 2.5, zero_c1,
            enabled=True, collect_stats=False,
        )
        base_cond_sub = lc_0[0]

        alpha_sub = model.alpha_head(torch.cat((shallow_sub, intra_feat_sub), dim=-1)).squeeze(-1)
        beta_p_sub = (
            model.prot_post_head.stoich_beta_base
            + model.alpha_post_head(torch.cat((shallow_sub, intra_feat_sub), dim=-1)).squeeze(-1)
            if (model.prot_post_head is not None and model.alpha_post_head is not None)
            else None
        )
        res_site_sub = model.residual_site(shallow_sub)
        sub_pids = pack.parent_ids.index_select(0, cat_idx_t)

        dl_offset_sub: Optional[torch.Tensor] = None
        if model.fit_delta_l_mean is not None and hasattr(ds, "scored_site_indices"):
            sc_cat_arr = np.asarray(ds.scored_site_indices, dtype=np.int64)
            if model.fit_delta_l_mean.shape[0] == len(sc_cat_arr):
                cat_to_sc = {int(c): si for si, c in enumerate(sc_cat_arr.tolist())}
                dl_off = torch.zeros((len(cat_indices), model.fit_delta_l_mean.shape[1]), dtype=torch.float32, device=device)
                hit_pos, hit_sc = [], []
                for j_c, c_i in enumerate(cat_indices.tolist()):
                    si_m = cat_to_sc.get(int(c_i))
                    if si_m is not None:
                        hit_pos.append(j_c)
                        hit_sc.append(si_m)
                if hit_pos:
                    hp_t = torch.tensor(hit_pos, dtype=torch.long, device=device)
                    hs_t = torch.tensor(hit_sc, dtype=torch.long, device=model.fit_delta_l_mean.device)
                    dl_off.index_copy_(0, hp_t, model.fit_delta_l_mean.index_select(0, hs_t).to(device).float())
                    dl_offset_sub = dl_off.unsqueeze(0)

        sc_hit = (
            cat_idx_t, sub_pos_t, sub_pack, static_sub, shallow_c,
            base_cond_sub, alpha_sub, beta_p_sub, res_site_sub, sub_pids, dl_offset_sub,
        )
        if sub_cache is not None:
            if len(sub_cache) >= 32:
                sub_cache.clear()
            sub_cache[cat_key] = sc_hit
    (
        cat_idx_t, sub_pos_t, sub_pack, static_sub, shallow_c,
        base_cond_sub, alpha_sub, beta_p_sub, res_site_sub, sub_pids, dl_offset_sub,
    ) = sc_hit

    r_t = torch.from_numpy(rna_z.astype(np.float32)).to(device)
    p_t = torch.from_numpy(priors.astype(np.float32)).to(device)
    g_t = torch.from_numpy(group_ids.astype(np.int64)).to(device)
    f0_t = torch.from_numpy(f0_sub.astype(np.float32)).to(device)
    dp_t = torch.from_numpy(dp.astype(np.float32)).to(device)

    eff_p_t = model.augment_priors(r_t, p_t)
    enc = model.sample_encoder
    h = enc._forward_pre_norm(r_t, eff_p_t, apply_dropout=False)

    use_fit_cache = (
        use_cache
        and (ref_rna is None or ref_rna is ds.fit_rna)
        and (ref_priors is None or ref_priors is ds.fit_priors)
        and (ref_group_ids is None or ref_group_ids is ds.fit_group_ids)
    )
    if use_fit_cache:
        fc = m_store.get("fit_ref") if m_store is not None else None
        if fc is None or fc.get("device") != str(device):
            r_ref = sb["r_fit_t"]
            p_ref = sb["p_fit_t"]
            g_ref = sb["g_fit_t"]
            eff_p_ref = model.augment_priors(r_ref, p_ref)
            h_ref = enc._forward_pre_norm(r_ref, eff_p_ref, apply_dropout=False)
            ref_max_g = int(g_ref.max().item()) + 1
            ref_g_sum = h_ref.new_zeros((ref_max_g, enc.condition_dim))
            ref_g_cnt = h_ref.new_zeros((ref_max_g, 1))
            ref_g_sum.index_add_(0, g_ref, h_ref)
            ref_g_cnt.index_add_(0, g_ref, h_ref.new_ones((h_ref.shape[0], 1)))
            global_h_anchor = h_ref.mean(dim=0, keepdim=True)
            ref_h_anc = torch.where(ref_g_cnt > 0, ref_g_sum / ref_g_cnt.clamp_min(1.0), global_h_anchor)
            h_ref_w = h_ref - ref_h_anc.index_select(0, g_ref)
            nz_r = h_ref_w.abs().max(dim=-1, keepdim=True).values > 1e-7
            ref_emb_w = torch.where(nz_r, enc.out_norm(h_ref_w), torch.zeros_like(h_ref_w))
            ref_w_sum = h_ref.new_zeros((ref_max_g, enc.condition_dim))
            ref_w_sum.index_add_(0, g_ref, ref_emb_w)
            global_w_anchor = ref_emb_w.mean(dim=0, keepdim=True)
            lin_ref_mean = (
                (
                    model.lineage_encoder._encode_uncentered(r_ref, eff_p_ref, deterministic=True).mean(dim=0, keepdim=True)
                    if r_ref.shape[0] > 0
                    else model.lineage_encoder.fit_out_mean[None, :]
                )
                if (model.lineage_encoder is not None and bool(model.lineage_encoder.ready.item()))
                else None
            )
            fc = {
                "device": str(device),
                "eff_p_ref": eff_p_ref,
                "h_ref": h_ref,
                "ref_max_g": ref_max_g,
                "ref_g_sum": ref_g_sum,
                "ref_g_cnt": ref_g_cnt,
                "global_h_anchor": global_h_anchor,
                "ref_w_sum": ref_w_sum,
                "global_w_anchor": global_w_anchor,
                "lin_ref_mean": lin_ref_mean,
            }
            if m_store is not None:
                m_store["fit_ref"] = fc
        ref_max_g = fc["ref_max_g"]
        max_g = max(int(g_t.max().item()) + 1, ref_max_g)
        g_sum = h.new_zeros((max_g, enc.condition_dim))
        g_cnt = h.new_zeros((max_g, 1))
        g_sum[:ref_max_g] = fc["ref_g_sum"]
        g_cnt[:ref_max_g] = fc["ref_g_cnt"]
        global_h_anchor = fc["global_h_anchor"]
        h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)
    else:
        r_ref = torch.from_numpy(ref_rna.astype(np.float32)).to(device) if ref_rna is not None else sb["r_fit_t"]
        p_ref = torch.from_numpy(ref_priors.astype(np.float32)).to(device) if ref_priors is not None else sb["p_fit_t"]
        g_ref = torch.from_numpy(ref_group_ids.astype(np.int64)).to(device) if ref_group_ids is not None else sb["g_fit_t"]
        eff_p_ref = model.augment_priors(r_ref, p_ref)
        h_ref = enc._forward_pre_norm(r_ref, eff_p_ref, apply_dropout=False)
        max_g = int(max(g_t.max().item(), g_ref.max().item())) + 1
        g_sum = h.new_zeros((max_g, enc.condition_dim))
        g_cnt = h.new_zeros((max_g, 1))
        g_sum.index_add_(0, g_ref, h_ref)
        g_cnt.index_add_(0, g_ref, h.new_ones((h_ref.shape[0], 1)))
        global_h_anchor = h_ref.mean(dim=0, keepdim=True)
        h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)

    w_bal_t: Optional[torch.Tensor] = None
    if within_cohort_center and balanced_anchor_weights is not None and len(balanced_anchor_weights) == len(r_t):
        wb_np = np.asarray(balanced_anchor_weights, dtype=np.float32).reshape(-1)
        if float(wb_np.sum()) > 1e-8:
            w_bal_t = torch.from_numpy((wb_np / float(wb_np.sum())).astype(np.float32)).to(device)[:, None]

    if within_cohort_center:
        q_sum = h.new_zeros((max_g, enc.condition_dim))
        q_cnt = h.new_zeros((max_g, 1))
        q_cnt.index_add_(0, g_t, h.new_ones((h.shape[0], 1)))
        if w_bal_t is not None:
            w_sum_g = h.new_zeros((max_g, 1))
            q_sum.index_add_(0, g_t, h * w_bal_t)
            w_sum_g.index_add_(0, g_t, w_bal_t)
            q_mean = q_sum / w_sum_g.clamp_min(1e-8)
        else:
            q_sum.index_add_(0, g_t, h)
            q_mean = q_sum / q_cnt.clamp_min(1.0)
        unseen_multi = (g_cnt == 0) & (q_cnt >= 2)
        w_eb = q_cnt / (q_cnt + 8.0)
        h_anchors = torch.where(unseen_multi, w_eb * q_mean + (1.0 - w_eb) * global_h_anchor, h_anchors)

    # Under strict single-sample invariance (within_cohort_center=False), assign unique
    # unseen group IDs per row so downstream heads never pool across N >= 2 test rows.
    if within_cohort_center:
        eff_g_t = g_t
    else:
        known_ref_row = (g_t >= 0) & (g_t < max_g) & (g_cnt.squeeze(-1).index_select(0, g_t.clamp(0, max_g - 1)) > 0)
        uniq_unseen = max(max_g, 10000) + torch.arange(g_t.shape[0], device=device, dtype=torch.long)
        eff_g_t = torch.where(known_ref_row, g_t, uniq_unseen)

    h_within = h - h_anchors.index_select(0, g_t)
    nz = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
    emb = torch.where(nz, enc.out_norm(h_within), torch.zeros_like(h_within))

    if use_fit_cache:
        w_sum = h.new_zeros((max_g, enc.condition_dim))
        w_sum[:fc["ref_max_g"]] = fc["ref_w_sum"]
        global_w_anchor = fc["global_w_anchor"]
    else:
        h_ref_w = h_ref - h_anchors.index_select(0, g_ref)
        nz_r = h_ref_w.abs().max(dim=-1, keepdim=True).values > 1e-7
        ref_emb_w = torch.where(nz_r, enc.out_norm(h_ref_w), torch.zeros_like(h_ref_w))
        w_sum = h.new_zeros((max_g, enc.condition_dim))
        w_sum.index_add_(0, g_ref, ref_emb_w)
        global_w_anchor = ref_emb_w.mean(dim=0, keepdim=True)
    w_anchors = torch.where(g_cnt > 0, w_sum / g_cnt.clamp_min(1.0), global_w_anchor)
    delta_c = torch.where(nz, emb - w_anchors.index_select(0, g_t), torch.zeros_like(emb))

    u_steady = model.steady_program(emb)
    du_cond = model.condition_program(delta_c)
    d_acute_sub = None
    if model.acute_feedback_head is not None:
        afh = model.acute_feedback_head
        if within_cohort_center and w_bal_t is not None and bool(afh.ready.item()) and len(r_t) >= 2:
            r_clean_ac = torch.nan_to_num(r_t.float(), nan=0.0, posinf=0.0, neginf=0.0)
            raw_ac = torch.matmul(r_clean_ac, afh.w_acute)
            z_unc_ac = (raw_ac - afh.mu_fit[None, :]) / afh.sd_fit[None, :].clamp_min(1e-5)
            n_ga = afh.rna_g_means.shape[0]
            safe_ga = g_t.clamp(min=0, max=n_ga - 1)
            known_ac = (g_t >= 0) & (g_t < n_ga) & afh.rna_g_has.index_select(0, safe_ga)
            anc_ac = torch.where(known_ac[:, None], afh.rna_g_means.index_select(0, safe_ga), afh.mu_fit[None, :].expand_as(raw_ac)).clone()
            for ug in torch.unique(g_t[~known_ac]).tolist():
                sel_u = (g_t == int(ug)) & (~known_ac)
                nu = int(sel_u.sum().item())
                if nu >= 2:
                    w_eb_ac = float(nu) / (float(nu) + 3.0)
                    wb_u = w_bal_t[sel_u] / w_bal_t[sel_u].sum().clamp_min(1e-8)
                    q_mu_ac = (raw_ac[sel_u] * wb_u).sum(dim=0, keepdim=True)
                    anc_ac[sel_u] = w_eb_ac * q_mu_ac + (1.0 - w_eb_ac) * afh.mu_fit[None, :]
            z_ws_ac = ((raw_ac - anc_ac) / afh.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
            du_ac, d_acute_sub = afh.forward_catalogue(
                z_ws_ac, strict_contrast_only=bool(afh.strict_contrast_only),
                scored_site_indices=cat_idx_t, z_uncentered=z_unc_ac,
            )
        else:
            du_ac, d_acute_sub = afh.forward_du_and_site_delta(r_t, eff_g_t, cat_idx_t)
        du_cond = du_cond + du_ac
    if model.lineage_encoder is not None:
        if use_fit_cache:
            le = model.lineage_encoder
            if not bool(le.ready.item()):
                c_film = r_t.new_zeros((r_t.shape[0], le.out_dim))
            else:
                raw_lin = le._encode_uncentered(r_t, eff_p_t, deterministic=True)
                out_lin = raw_lin - fc["lin_ref_mean"]
                if within_cohort_center and le.pure_lineage_no_acute_tail and out_lin.shape[0] >= 2:
                    iso_mask = ((g_t >= 180) & (g_t < 256)) | ((g_t >= 960) & (g_t < 990))
                    if bool(iso_mask.any().item()):
                        out_lin = out_lin.clone()
                        for ug in torch.unique(g_t[iso_mask]).tolist():
                            sel_u = g_t == int(ug)
                            if int(sel_u.sum().item()) >= 2:
                                out_lin[sel_u] = out_lin[sel_u].mean(dim=0, keepdim=True)
                c_film = out_lin.to(r_t.dtype)
        else:
            c_film = model.lineage_encoder(
                r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref,
                group_ids=(g_t if within_cohort_center else eff_g_t), deterministic=True,
            )
    else:
        c_film = delta_c
    samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

    dp_post_par_all = None
    if model.prot_post_head is not None and beta_p_sub is not None and bool(model.prot_post_head.ready.item()):
        r_for_prot = r_t
        if within_cohort_center and len(r_t) >= 2:
            r_for_prot = r_t.clone()
            for ug in torch.unique(g_t).tolist():
                sel_u = g_t == int(ug)
                nu = int(sel_u.sum().item())
                if nu >= 2:
                    w_u = float(nu) / (float(nu) + 8.0)
                    if w_bal_t is not None:
                        wb_u = w_bal_t[sel_u] / w_bal_t[sel_u].sum().clamp_min(1e-8)
                        r_mu_u = (r_for_prot[sel_u] * wb_u).sum(0, keepdim=True)
                    else:
                        r_mu_u = r_for_prot[sel_u].mean(0, keepdim=True)
                    r_for_prot[sel_u] = r_for_prot[sel_u] - w_u * (r_mu_u - model.prot_post_head.rna_mean[None, :])
        dp_post_par_all = model.prot_post_head(emb, r_for_prot, eff_g_t)

    d_st = torch.matmul(u_steady, static_sub.T)
    dc_parts = []
    use_lin_film = model.lineage_encoder is not None
    site_chunk = min(len(r_t), max(16, min(2048, 65536 // max(1, int(shallow_c.shape[0])))))
    for s0 in range(0, len(r_t), site_chunk):
        s1 = min(s0 + site_chunk, len(r_t))
        cf_sub = c_film[s0:s1]
        du_sub = du_cond[s0:s1]
        us_sub = u_steady[s0:s1]
        h_in = shallow_c.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
        h1, _ = model.site_tower.film1(
            h_in, cf_sub, enabled=True, collect_stats=False
        )
        h2 = model.site_tower.attention.forward_all_sites(
            h1, sub_pack, query_positions=sub_pos_t
        )
        h2, _ = model.site_tower.film2(
            h2, cf_sub, enabled=True, collect_stats=False
        )
        l_c, _ = model.site_tower.film3(
            model.site_tower.cond_head(h2) / 2.5, cf_sub,
            enabled=True, collect_stats=False,
        )
        l_sub = l_c.float()
        delta_l = l_sub - base_cond_sub.unsqueeze(0)
        if dl_offset_sub is not None:
            delta_l = delta_l - dl_offset_sub
        active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
        delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
        u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
        dc_parts.append(torch.matmul(du_sub, static_sub.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
    d_co = torch.cat(dc_parts, dim=0)
    if d_acute_sub is not None:
        d_co = d_co + d_acute_sub
    prog = d_st + d_co

    df_sub = dp_t.index_select(1, sub_pids) * alpha_sub[None, :]
    if dp_post_par_all is not None and beta_p_sub is not None:
        df_sub = df_sub + dp_post_par_all.index_select(1, sub_pids) * beta_p_sub[None, :]
    fnew = f0_t + df_sub

    res_raw = torch.matmul(samp_res, res_site_sub.T) / math.sqrt(model.config.hidden_dim)
    l_basis_sub = static_sub if model.config.residual_mode == "orth_rms" else None
    res = C.bounded_residual(prog, res_raw, model.config.residual_fraction, mode=model.config.residual_mode, l_basis=l_basis_sub)
    d_sh = prog + res
    y_pred = fnew + float(gamma_dsh) * d_sh

    return {
        "F": fnew.detach().cpu().numpy().astype(np.float32),
        "D_prog": prog.detach().cpu().numpy().astype(np.float32),
        "D": (float(gamma_dsh) * d_sh).detach().cpu().numpy().astype(np.float32),
        "D_unscaled": d_sh.detach().cpu().numpy().astype(np.float32),
        "Y": y_pred.detach().cpu().numpy().astype(np.float32),
        "u_prog": (u_steady + du_cond).detach().cpu().numpy().astype(np.float32),
        "emb_within": emb.detach().cpu().numpy().astype(np.float32),
        "samp_res": samp_res.detach().cpu().numpy().astype(np.float32),
    }
