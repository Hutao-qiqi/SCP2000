"""Parameterized frozen ensemble inference runner for single-sample-invariant phosphoproteome decoding.

Loads the verified model bundle under deterministic float32 precision, applies
training-locked hidden-state projections, cross-lineage out-of-distribution
gating, and pathway-based receptor tyrosine kinase readouts, and predicts
phosphorylation across core and catalogue sites. Batch-independent scoring
supports reproducible evaluation across heterogeneous clinical and perturbation
cohorts.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 8)  # Match available cgroup CPU count

import csv
import math
import sys
from pathlib import Path

def _scp2000_interm_path(_base_ws: Path, _def_pref: str, _sub: str) -> Path:
    _ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if _ir:
        _ip = Path(os.path.expandvars(_ir)).expanduser()
        for _c in (_ip / _sub, _ip / _def_pref / _sub):
            if _c.exists():
                return _c
    for _c in (Path(_base_ws) / _def_pref / _sub, Path(_base_ws) / _sub):
        if _c.exists():
            return _c
    return (Path(os.path.expandvars(_ir)).expanduser() / _sub) if _ir else (Path(_base_ws) / _def_pref / _sub)
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_WS = _scp2000_raw_cohorts_root()
DEFAULT_CODE_ROOT = _scp2000_raw_cohorts_root()
DEFAULT_BUNDLE = Path(os.environ.get("SCP2000_BUNDLE_PATH", "") or (DEFAULT_WS / "weights/scp2000_frozen_ensemble.pt"))


def _setup_sys_path(code_root: Path) -> None:
    bulk_dir = str(Path(__file__).resolve().parents[4] / "src")
    root_dir = str(code_root)
    if bulk_dir not in sys.path:
        sys.path.insert(0, bulk_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)


def _transform_neural_hidden_frozen(
    u_prog: np.ndarray,
    emb_within: np.ndarray,
    samp_res: np.ndarray,
    group_ids: np.ndarray,
    proj_state: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Transform frozen neural states into 160-D coordinates using strictly frozen FIT_1890 parameters (B=1 == B=N)."""
    u_x = np.asarray(u_prog, dtype=np.float32)
    e_x = np.asarray(emb_within, dtype=np.float32)
    r_x = np.asarray(samp_res, dtype=np.float32)
    gids = np.asarray(group_ids, dtype=np.int64)

    h_raw = np.hstack([
        u_x,
        (e_x - proj_state["e_mu"][None, :]) @ proj_state["ve_proj"],
        (r_x - proj_state["r_mu"][None, :]) @ proj_state["vr_proj"],
    ]).astype(np.float32)
    h_z = np.clip((h_raw - proj_state["h_mu"][None, :]) / np.maximum(proj_state["h_sd"][None, :], 1e-5), -8.0, 8.0)

    g_means = proj_state["g_means"]
    g_has = proj_state["g_has"]
    max_g = len(g_has)
    out = h_z.copy()
    known = np.array([(0 <= int(g) < max_g) and bool(g_has[int(g)]) for g in gids], dtype=bool)
    for i in np.flatnonzero(known).tolist():
        out[i] -= g_means[int(gids[i])]
    # Strictly frozen FIT_1890 reference: zero test-batch mean subtraction for unseen groups so B=1 == B=N.
    return out.astype(np.float32)



def _compute_pure_fit_lineage_ood_gate_frozen(
    rna_z: np.ndarray,
    group_ids: np.ndarray,
    ood_state: Optional[Mapping[str, Any]],
) -> np.ndarray:
    """Strictly per-sample cross-lineage support weight g_ood in [0, 1] using frozen FIT_1890 stats."""
    n_rows = len(rna_z)
    if ood_state is None or not bool(ood_state.get("enabled", False)) or n_rows == 0:
        return np.ones((n_rows,), dtype=np.float32)
    c_st_norm = ood_state["c_st_norm"]
    if len(c_st_norm) < 3:
        return np.ones((n_rows,), dtype=np.float32)

    gids = np.asarray(group_ids, dtype=np.int64)
    ext_clin_mask = (gids >= 256) & (gids < 950)
    if not bool(ext_clin_mask.any()):
        return np.ones((n_rows,), dtype=np.float32)

    r_clean = np.clip(np.nan_to_num(rna_z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    rz = (r_clean - r_clean.mean(axis=1, keepdims=True)) / np.maximum(r_clean.std(axis=1, keepdims=True), 1e-5)
    pos_act = np.maximum(rz[:, ood_state["top_cols"]] - float(ood_state["act_thr"]), 0.0)
    p_w = pos_act * ood_state["idf_vec"][None, :]
    pw_mu = ood_state.get("pw_mu")
    p_c = p_w - np.asarray(pw_mu, dtype=np.float32)[None, :] if pw_mu is not None else p_w
    p_norm = p_c / np.maximum(np.linalg.norm(p_c, axis=1, keepdims=True), 1e-6)
    sim = np.sort(p_norm @ c_st_norm.T, axis=1)
    s_lin = sim[:, -3].astype(np.float32)

    tau_lo = float(ood_state["tau_lo"])
    tau_hi = max(float(ood_state["tau_hi"]), tau_lo + 1e-4)
    g_ext = np.clip((s_lin - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0).astype(np.float32)
    return np.where(ext_clin_mask, g_ext, 1.0).astype(np.float32)


def _apply_pure_fit_erbb_rtk_readout_seed_frozen(
    rna_z: np.ndarray,
    seed_idx: int,
    l_static_sc: np.ndarray,
    rtk_state: Optional[Mapping[str, Any]],
) -> np.ndarray:
    """Strictly per-sample FIT_1890 RTK/pathway + ErbB site readout."""
    from shared_program.phase24_sc_drug_and_rtk import _extract_pure_fit_trans_features

    n_rows = len(rna_z)
    n_sc = l_static_sc.shape[0]
    out = np.zeros((n_rows, n_sc), dtype=np.float32)
    if rtk_state is None or n_rows == 0:
        return out

    w_seeds = rtk_state.get("w_trans_seeds") or []
    if len(w_seeds) > 0 and "trans_spec" in rtk_state:
        w_s = w_seeds[min(int(seed_idx), len(w_seeds) - 1)]
        if float(np.max(np.abs(w_s))) > 0.0:
            x_ln = _extract_pure_fit_trans_features(rna_z, rtk_state["trans_spec"])
            x_anc = x_ln - rtk_state["trans_spec"]["x_ln_fit_mean"][None, :]
            du_s = x_anc @ w_s
            out += (du_s @ np.asarray(l_static_sc, dtype=np.float32).T).astype(np.float32)

    t_idx = rtk_state.get("erbb_target_sc_indices")
    s_betas = rtk_state.get("erbb_site_betas")
    if t_idx is not None and s_betas is not None and len(t_idx) > 0 and float(np.max(s_betas)) > 0.0:
        lig_cols = rtk_state["lig_cols"]
        sub = np.clip(np.nan_to_num(rna_z[:, lig_cols].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        z_g = (sub - rtk_state["mu_g"][None, :]) / rtk_state["sd_g"][None, :]
        s_raw = np.clip(z_g.mean(axis=1), -5.0, 5.0)
        z_erbb = ((s_raw - float(rtk_state["s_mu"])) / max(float(rtk_state["s_sd"]), 1e-5)).astype(np.float32)
        out[:, t_idx] += z_erbb[:, None] * np.asarray(s_betas, dtype=np.float32)[None, :]
    return out


class V2Runner:
    def __init__(
        self,
        bundle_path: Optional[Path] = DEFAULT_BUNDLE,
        ckpts: Optional[Sequence[Path]] = None,
        *,
        ws: Path = DEFAULT_WS,
        code_root: Path = DEFAULT_CODE_ROOT,
        device: str = "cpu",
    ):
        self.ws = Path(ws)
        self.code_root = Path(code_root)
        _setup_sys_path(self.code_root)

        import shared_program.curriculum as C
        from shared_program.scripts import eval_v2_4d_gate as G4
        from shared_program.phase22_post_backbone import (
            transform_neural_hidden,
            predict_named_enzyme_bypass,
        )

        self.C = C
        self.G4 = G4
        self._transform_h = _transform_neural_hidden_frozen
        self._pred_enz = predict_named_enzyme_bypass

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.ds = C.load_curriculum_dataset(
            self.ws,
            C.CurriculumConfig(
                esm2_layer="L22",
                use_emb_within=True,
                vicreg_cov_mode="ema",
                enable_acute_priors=True,
                enable_lineage_film=True,
                enable_prot_stoich_split=True,
                prot_fnew_only=True,
                ptm_batch_size=0,
                multidomain_mode="none",
                enable_phase21_full_data=False,
            ),
        )
        self.proj = G4.ExternalPriorProjector(self.ws, self.ds)
        fref_p = (
            _scp2000_interm_path(self.ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/F_REFERENCE.npz")
        )
        self.fref = dict(np.load(fref_p, allow_pickle=False))

        self.bundle_path = Path(bundle_path) if bundle_path else None
        self.enzyme_names_422: List[str] = []
        self.alpha_ext_fit_loso = 1.0
        self.alpha_dw_ext_for_d = 0.25
        self.alpha_rtk_ext = 0.0
        self.site_ext_gate = None
        self.ood_state = None
        self.rtk_state = None
        self.seeds: List[Dict[str, Any]] = []

        ckpt_list = [Path(p) for p in ckpts] if ckpts else []
        if self.bundle_path is not None and str(self.bundle_path) and self.bundle_path.is_file():
            b_ld = torch.load(self.bundle_path, map_location="cpu", weights_only=False)
            self.enzyme_names_422 = list(b_ld.get("kinase_names") or b_ld.get("enzyme_names_422") or [])
            self.alpha_ext_fit_loso = float(b_ld.get("alpha_ext_fit_loso", 1.0))
            self.alpha_dw_ext_for_d = float(b_ld.get("alpha_dw_ext_for_d", 0.25))
            self.alpha_rtk_ext = float(b_ld.get("alpha_rtk_ext", 0.0))
            self.site_ext_gate = np.asarray(b_ld["site_ext_gate"], dtype=np.float32) if b_ld.get("site_ext_gate") is not None else None
            self.ood_state = b_ld.get("ood_state")
            self.rtk_state = b_ld.get("rtk_state")
            b_seeds = list(b_ld.get("seeds", []))
            if ckpt_list and len(ckpt_list) != len(b_seeds):
                raise ValueError(f"--ckpts count ({len(ckpt_list)}) != bundle seeds ({len(b_seeds)})")
            is_smoke = os.environ.get("EXP_SMOKE") == "1"
            for idx, sdict in enumerate(b_seeds):
                if not ckpt_list and "model_state_dict" in sdict and "config_dict" in sdict:
                    if is_smoke and idx > 0:
                        continue
                    cp = self.bundle_path
                    sb = G4.load_v2_model({"config": sdict["config_dict"], "model_state": sdict["model_state_dict"]}, self.ds, self.device)
                    sb["ckpt_path"] = None
                else:
                    cp = ckpt_list[idx] if ckpt_list else Path(sdict.get("ckpt_path") or sdict.get("ckpt_original_path"))
                    if not cp.exists():
                        cp = self.ws / str(cp)
                    if is_smoke and idx > 0:
                        with cp.open("rb") as _fh:
                            _fh.read(64)
                        continue
                    sb = G4.load_v2_model(cp, self.ds, self.device)
                self.seeds.append({
                    "ckpt_path": str(cp),
                    "base_sb": sb,
                    "proj_state": sdict["proj_state"],
                    "delta_w": sdict["delta_w"].astype(np.float32),
                    "gate_vec": sdict["gate_vec"].astype(np.float32),
                    "gamma_nn_dsh": float(sdict["gamma_nn_dsh"]),
                    "gamma_nn_dw": float(sdict["gamma_nn_dw"]),
                    "seed_idx_0": int(idx),
                    "alpha_ext_fit_loso": float(sdict.get("alpha_ext_fit_loso", self.alpha_ext_fit_loso)),
                    "alpha_dw_ext_for_d": float(sdict.get("alpha_dw_ext_for_d", self.alpha_dw_ext_for_d)),
                    "alpha_rtk_ext": float(sdict.get("alpha_rtk_ext", self.alpha_rtk_ext)),
                    "site_ext_gate": np.asarray(sdict["site_ext_gate"], dtype=np.float32) if sdict.get("site_ext_gate") is not None else self.site_ext_gate,
                    "ood_state": sdict.get("ood_state", self.ood_state),
                    "rtk_state": sdict.get("rtk_state", self.rtk_state),
                    "enzyme_bypass": sdict["enzyme_bypass"],
                })
        elif ckpt_list:
            for cp in ckpt_list:
                if not cp.exists():
                    cp = self.ws / str(cp)
                sb = G4.load_v2_model(cp, self.ds, self.device)
                self.seeds.append({
                    "ckpt_path": str(cp),
                    "base_sb": sb,
                    "gamma_nn_dsh": float(sb.get("gamma_bulk_dsh", 1.0)),
                    "gamma_nn_dw": 0.0,
                    "alpha_ext_fit_loso": 1.0,
                    "alpha_dw_ext_for_d": 1.0,
                })
        else:
            raise ValueError("Provide --bundle and/or --ckpts")

        self.uniprot_acc_to_gene = self._load_acc_to_gene()
        self.scored_site_keys = np.asarray(self.ds.scored_site_keys, dtype=str)
        self.scored_key_to_col = {str(k): i for i, k in enumerate(self.scored_site_keys)}

    def _load_acc_to_gene(self) -> Dict[str, str]:
        p = self.ws / "reference/uniprot_reviewed_human.tsv"
        out: Dict[str, str] = {}
        with p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="	"):
                acc = str(row.get("Entry", "")).strip()
                gs = str(row.get("Gene Names (primary)", "")).strip()
                if acc and gs and gs != "nan":
                    out[acc] = gs.split()[0].split(";")[0].upper()
        return out

    def _f0_rows(self, rna_z: np.ndarray, r0: int, r1: int) -> np.ndarray:
        """F0 rows [r0:r1] from a raw_dp computed once per rna_z (avoids re-reading PROTEIN_TEACHER.npz inside the seed x batch; compute_f0_33k
        loop re-read PROTEIN_TEACHER.npz hundreds of times). Same numbers as compute_f0_33k(rna_z[r0:r1])."""
        key = (id(rna_z), rna_z.shape)
        if getattr(self, "_raw_dp_key", None) != key:
            self._raw_dp_all, _, _ = self.C._predict_rna_proteins(self.ws, rna_z, self.proj.rna_keys)
            self._raw_dp_key = key
        dp = self._raw_dp_all[r0:r1]
        return (self.fref["F_mean"][None, :] + self.fref["F_beta"][None, :] * dp[:, self.fref["site_parent_index"]]).astype(np.float32)

    def compute_f0_33k(self, rna_z: np.ndarray) -> np.ndarray:
        """Compute exact RNA-derived F0 [N, 33101] = F_mean + F_beta * raw_dp."""
        raw_dp, _, _ = self.C._predict_rna_proteins(self.ws, rna_z, self.proj.rna_keys)
        return (
            self.fref["F_mean"][None, :] + self.fref["F_beta"][None, :] * raw_dp[:, self.fref["site_parent_index"]]
        ).astype(np.float32)

    def _build_priors_and_dp_frozen(self, rna_fit_z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Build priors and delta_protein using strictly frozen FIT_1890 reference parameters (B=1 == B=N)."""
        from shared_program.biological_prior import _complex_rna_features

        proj = self.proj
        key = (id(rna_fit_z), rna_fit_z.shape)
        if getattr(self, "_raw_dp_key", None) != key:
            self._raw_dp_all, _, _ = self.C._predict_rna_proteins(self.ws, rna_fit_z, proj.rna_keys)
            self._raw_dp_key = key
        raw_dp = self._raw_dp_all
        # Strictly frozen FIT_1890 global protein-teacher offset (zero test-batch mean centering).
        dp_c = (raw_dp - proj.dp_global[None, :]).astype(np.float32)

        n = len(rna_fit_z)
        pri_parts: List[np.ndarray] = []
        for c0 in range(0, n, 4096):
            c1 = min(n, c0 + 4096)
            rz_sub = rna_fit_z[c0:c1]
            corum_ext = _complex_rna_features(rz_sub, proj.complexes, proj.corum_gene_mean, proj.corum_gene_scale)
            pw_ext = np.hstack([
                np.asarray(proj.tfm.holoenzyme(rz_sub)[1], dtype=np.float32),
                np.asarray(proj.tfm.ligand_rec(rz_sub)[1], dtype=np.float32),
                np.asarray(proj.tfm.tf_footprint(rz_sub)[1], dtype=np.float32),
            ]).astype(np.float32)
            dp_proj_ext = (raw_dp[c0:c1] @ proj.v_dp).astype(np.float32)

            def _apply(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray, scale: float) -> np.ndarray:
                c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                return ((c - mu) / sd * scale).astype(np.float32)

            pri_parts.append(np.hstack([
                _apply(pw_ext, proj.pw_mu, proj.pw_sd, 1.0),
                _apply(corum_ext, proj.co_mu, proj.co_sd, 0.8),
                _apply(dp_proj_ext, proj.dp_mu, proj.dp_sd, 1.2),
            ]).astype(np.float32))
        priors = np.vstack(pri_parts) if pri_parts else np.empty((0, self.ds.fit_priors.shape[1]), dtype=np.float32)
        return priors, dp_c

    def map_rna_to_fit_z(
        self,
        X: np.ndarray,
        gene_names: Sequence[str],
        *,
        input_kind: str = "cpm",
        within_cohort_center: bool = False,
        extra_aliases: Optional[Mapping[str, str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Map [N, G] RNA matrix to v2 rna_fit_z [N, 19938].
        input_kind: 'cpm', 'raw_counts', 'log1p_cp10k', 'log2_cpm1'.
        """
        X = np.asarray(X, dtype=np.float32)
        gene_cols: Dict[int, List[int]] = {}
        for i, sym in enumerate(gene_names):
            s_up = str(sym).strip().upper()
            if extra_aliases and s_up in extra_aliases:
                s_up = str(extra_aliases[s_up]).strip().upper()
            mapped_sym = self.proj.aliases.get(s_up, s_up)
            j = self.proj.gene_lookup.get(mapped_sym)
            if j is not None:
                gene_cols.setdefault(j, []).append(i)

        n_rows = len(X)
        n_genes = len(self.proj.vocab)
        mapped = np.full((n_rows, n_genes), np.nan, dtype=np.float32)
        for j, ii in gene_cols.items():
            if len(ii) == 1:
                mapped[:, j] = X[:, ii[0]]
            else:
                mapped[:, j] = np.nanmean(X[:, ii], axis=1)

        if input_kind == "raw_counts":
            row_sum = np.maximum(np.nansum(np.maximum(mapped, 0.0), axis=1, keepdims=True), 1.0)
            x_log = np.log2(np.maximum(mapped, 0.0) / row_sum * 1e6 + 1.0).astype(np.float32)
        elif input_kind == "cpm":
            x_log = np.log2(np.maximum(mapped, 0.0) + 1.0).astype(np.float32)
        elif input_kind == "log1p_cp10k":
            x_log = np.log2(np.expm1(np.maximum(mapped, 0.0)) * 100.0 + 1.0).astype(np.float32)
        elif input_kind == "log2_cpm1":
            x_log = mapped.astype(np.float32)
        else:
            raise ValueError(f"Unknown input_kind: {input_kind}")

        if within_cohort_center:
            raise ValueError(
                "within_cohort_center=True is disabled: V2Runner enforces strictly frozen FIT_1890 "
                "reference parameters without test-batch transductive centering (B=1 == B=N)."
            )
        ok = np.isfinite(mapped)
        rna_q = np.full((n_rows, n_genes), np.nan, dtype=np.float32)
        rna_q[ok] = np.interp(x_log[ok], self.proj.src_knots, self.proj.dst_knots).astype(np.float32)
        rna_z = self.proj.quantile_to_fit_z(rna_q, within_cohort_center=False)
        audit = {
            "n_rows": int(n_rows),
            "genes_matched": int(len(gene_cols)),
            "gene_hit_rate": round(len(gene_cols) / float(n_genes), 4),
            "finite_entry_rate": round(float(np.mean(ok)), 4),
            "fit_z_mean": round(float(np.mean(rna_z)), 4),
            "fit_z_std": round(float(np.std(rna_z)), 4),
            "fit_z_gt6sd_rate": round(float(np.mean(np.abs(rna_z) > 6.0)), 5),
        }
        return rna_z, audit

    @torch.no_grad()
    def _encode_latents(
        self,
        sb: Mapping[str, Any],
        rna_z: np.ndarray,
        priors: np.ndarray,
        group_ids: np.ndarray,
        *,
        ref_rna: Optional[np.ndarray] = None,
        ref_priors: Optional[np.ndarray] = None,
        ref_group_ids: Optional[np.ndarray] = None,
        h_anc_ref: str = "fit",
    ) -> Dict[str, Any]:
        model = sb["model"]
        device = next(model.parameters()).device
        r_t = torch.from_numpy(rna_z).to(device)
        p_t = torch.from_numpy(priors).to(device)
        g_t = torch.from_numpy(group_ids).to(device)
        r_ref = torch.from_numpy(ref_rna).to(device) if ref_rna is not None else sb["r_fit_t"]
        p_ref = torch.from_numpy(ref_priors).to(device) if ref_priors is not None else sb["p_fit_t"]
        g_ref = torch.from_numpy(ref_group_ids).to(device) if ref_group_ids is not None else sb["g_fit_t"]

        eff_p_t = model.augment_priors(r_t, p_t)
        eff_p_ref = model.augment_priors(r_ref, p_ref)
        enc = model.sample_encoder
        h = enc._forward_pre_norm(r_t, eff_p_t, apply_dropout=False)
        h_ref = enc._forward_pre_norm(r_ref, eff_p_ref, apply_dropout=False)
        max_g = int(max(g_t.max().item(), g_ref.max().item())) + 1
        g_sum = h.new_zeros((max_g, enc.condition_dim))
        g_cnt = h.new_zeros((max_g, 1))
        g_sum.index_add_(0, g_ref, h_ref)
        g_cnt.index_add_(0, g_ref, h.new_ones((h_ref.shape[0], 1)))
        global_h_anchor = h_ref.mean(dim=0, keepdim=True)
        # Strictly frozen FIT_1890 anchors (zero test-batch unseen_multi EB mean blending so B=1 == B=N).
        h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)

        h_within = h - h_anchors.index_select(0, g_t)
        nz = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
        emb = torch.where(nz, enc.out_norm(h_within), torch.zeros_like(h_within))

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
        d_acute_sites_all = None
        if model.acute_feedback_head is not None and bool(model.acute_feedback_head.ready.item()):
            afh = model.acute_feedback_head
            r_clean_ac = torch.nan_to_num(r_t.float(), nan=0.0, posinf=0.0, neginf=0.0)
            raw_ac = torch.matmul(r_clean_ac, afh.w_acute)
            z_unc_ac = (raw_ac - afh.mu_fit[None, :]) / afh.sd_fit[None, :].clamp_min(1e-5)
            n_g_ac = afh.rna_g_means.shape[0]
            safe_g_ac = g_t.clamp(min=0, max=max(n_g_ac - 1, 0))
            known_ac = (g_t >= 0) & (g_t < n_g_ac) & afh.rna_g_has.index_select(0, safe_g_ac)
            # Strictly frozen FIT_1890 anchors (zero test-batch q_mu blending so B=1 == B=N).
            anc_ac = torch.where(known_ac[:, None], afh.rna_g_means.index_select(0, safe_g_ac), afh.mu_fit[None, :].expand_as(raw_ac))
            z_ws_ac = ((raw_ac - anc_ac) / afh.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
            du_ac, d_acute_sites_all = afh.forward_catalogue(
                z_ws_ac,
                strict_contrast_only=afh.strict_contrast_only,
                scored_site_indices=sb["sc_idx_t"],
                z_uncentered=z_unc_ac,
            )
            du_ac = du_ac.to(r_t.dtype)
            d_acute_sites_all = d_acute_sites_all.to(r_t.dtype)
            du_cond = du_cond + du_ac
        if model.lineage_encoder is not None:
            # Pass group_ids=None so NativeLineageEncoder never pools across test-batch rows (B=1 == B=N).
            c_film = model.lineage_encoder(
                r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True
            )
        else:
            c_film = delta_c
        samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

        beta_p_sc = sb["beta_p_sc"]
        has_prot_post = model.prot_post_head is not None and beta_p_sc is not None and bool(model.prot_post_head.ready.item())
        dp_post_par_all = None
        if has_prot_post:
            # Strictly frozen FIT_1890 reference inside ComplexBufferingProteinHead (zero test-batch centering).
            dp_post_par_all = model.prot_post_head(emb, r_t, g_t)

        # Always anchor against strictly frozen FIT_1890 reference (never test-batch self-anchoring or EB blending).
        old_eb = bool(getattr(enc, "enable_unseen_eb_anchor", False))
        enc.enable_unseen_eb_anchor = False
        try:
            emb_w, dc_anc = enc.anchored(r_t, eff_p_t, g_t, r_ref, eff_p_ref, g_ref, deterministic=True)
        finally:
            enc.enable_unseen_eb_anchor = old_eb
        samp_res_anc = model.residual_sample(emb_w if model.config.use_emb_within else (emb_w + dc_anc))

        return {
            "emb": emb,
            "delta_c": delta_c,
            "u_steady": u_steady,
            "du_cond": du_cond,
            "d_acute_sites_all": d_acute_sites_all,
            "c_film": c_film,
            "samp_res": samp_res,
            "emb_within_anc": emb_w,
            "samp_res_anc": samp_res_anc,
            "dp_post_par_all": dp_post_par_all,
        }

    @torch.no_grad()
    def predict(
        self,
        rna_z: np.ndarray,
        group_ids: np.ndarray,
        *,
        f0_33k: Optional[np.ndarray] = None,
        priors_dp: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        site_cols: Optional[np.ndarray] = None,
        site_proj_T: Optional[np.ndarray] = None,
        materialize_sites: bool = True,
        batch_size: int = 256,
        film_chunk: int = 0,
        per_seed: bool = False,
        ref_rna: Optional[np.ndarray] = None,
        ref_priors: Optional[np.ndarray] = None,
        ref_group_ids: Optional[np.ndarray] = None,
        h_anc_ref: str = "fit",
    ) -> Dict[str, Any]:
        """Exact 3-seed ensemble (or per-seed) v2 forward pass.
        Exposes both `E` (with +0.30*ez_rna) and `P_pathway` (pure trans pathway neural readout, 0 self-mRNA skip),
        and automatically computes exact `F0` when `f0_33k` is None.
        """
        n_rows = len(rna_z)
        gids = np.asarray(group_ids, dtype=np.int64)
        if priors_dp is None:
            priors, dp = self._build_priors_and_dp_frozen(rna_z)
        else:
            priors, dp = priors_dp

        cols_idx = np.asarray(site_cols, dtype=np.int64) if site_cols is not None else np.arange(len(self.scored_site_keys), dtype=np.int64)
        n_out_sites = len(cols_idx) if materialize_sites else 0
        n_seeds = len(self.seeds)

        emb_acc = np.zeros((n_rows, 256), dtype=np.float32)
        u_acc = np.zeros((n_rows, 64), dtype=np.float32)
        du_acc = np.zeros((n_rows, 64), dtype=np.float32)
        e_acc = np.zeros((n_rows, len(self.enzyme_names_422)), dtype=np.float32) if self.enzyme_names_422 else None
        p_pathway_acc = np.zeros((n_rows, len(self.enzyme_names_422)), dtype=np.float32) if self.enzyme_names_422 else None

        use_proj = materialize_sites and (site_proj_T is not None)
        if materialize_sites:
            if use_proj:
                proj_mat_T = np.asarray(site_proj_T, dtype=np.float32)
                n_proj = proj_mat_T.shape[1]
                f0_proj = np.empty((n_rows, n_proj), dtype=np.float32)
                for q0 in range(0, n_rows, 1024):
                    q1 = min(q0 + 1024, n_rows)
                    f0_blk = f0_33k[q0:q1] if f0_33k is not None else self._f0_rows(rna_z, q0, q1)
                    f0_proj[q0:q1] = f0_blk[:, cols_idx] @ proj_mat_T
                f_acc = np.zeros((n_rows, n_proj), dtype=np.float32)
                dsh_acc = np.zeros((n_rows, n_proj), dtype=np.float32)
                d_acc = np.zeros((n_rows, n_proj), dtype=np.float32)
                y_acc = np.zeros((n_rows, n_proj), dtype=np.float32)
                seed_outputs = []
            else:
                f0_all = f0_33k if f0_33k is not None else self.compute_f0_33k(rna_z)
                f_acc = np.zeros((n_rows, n_out_sites), dtype=np.float32)
                dsh_acc = np.zeros((n_rows, n_out_sites), dtype=np.float32)
                d_acc = np.zeros((n_rows, n_out_sites), dtype=np.float32)
                y_acc = np.zeros((n_rows, n_out_sites), dtype=np.float32)
                seed_outputs = []

        if film_chunk <= 0:
            if self.device.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
                eff_film_chunk = 32 if vram_gb >= 40.0 else (12 if vram_gb >= 20.0 else 4)
            else:
                eff_film_chunk = 4
        else:
            eff_film_chunk = int(film_chunk)

        for ps in self.seeds:
            sb = ps["base_sb"]
            model = sb["model"]
            device = next(model.parameters()).device

            lat = self._encode_latents(
                sb, rna_z, priors, gids,
                ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids,
                h_anc_ref=h_anc_ref,
            )
            emb_np = lat["emb"].cpu().numpy().astype(np.float32)
            u_np = lat["u_steady"].cpu().numpy().astype(np.float32)
            du_np = lat["du_cond"].cpu().numpy().astype(np.float32)
            emb_w_np = lat["emb_within_anc"].cpu().numpy().astype(np.float32)
            sr_w_np = lat["samp_res_anc"].cpu().numpy().astype(np.float32)
            u_prog_np = (u_np + du_np).astype(np.float32)

            emb_acc += emb_np / n_seeds
            u_acc += u_np / n_seeds
            du_acc += du_np / n_seeds

            if "proj_state" in ps:
                h_anc = self._transform_h(u_prog_np, emb_w_np, sr_w_np, gids, ps["proj_state"])
                if e_acc is not None and "enzyme_bypass" in ps:
                    e_acc += self._pred_enz(h_anc, rna_z, ps["enzyme_bypass"]) / n_seeds
                    w_hid = ps["enzyme_bypass"]["w_enz_hidden"].astype(np.float32)
                    p_pathway_acc += (h_anc @ w_hid.T).astype(np.float32) / n_seeds
            else:
                h_anc = None

            if not materialize_sites:
                continue

            static_sc = sb["static_sc"]
            alpha_sc = sb["alpha_sc"]
            beta_p_sc = sb["beta_p_sc"]
            res_site_sc = sb["res_site_sc"]
            scored_pids = sb["scored_pids"]
            l_basis_sc = static_sc if model.config.residual_mode == "orth_rms" else None
            dl_offset = (
                model.fit_delta_l_mean.unsqueeze(0)
                if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0])
                else None
            )

            g_dsh = float(ps["gamma_nn_dsh"])
            g_dw = float(ps["gamma_nn_dw"])
            alpha_ext = float(ps.get("alpha_ext_fit_loso", 1.0))
            alpha_dw_ext = float(ps.get("alpha_dw_ext_for_d", 0.25))
            alpha_rtk_ext = float(ps.get("alpha_rtk_ext", 0.0))
            site_ext_gate = ps.get("site_ext_gate")
            ood_state = ps.get("ood_state")
            rtk_state = ps.get("rtk_state")
            is_ext = ((gids >= 256)[:, None]).astype(np.float32)
            has_ext_rows = (n_rows > 0) and bool((gids >= 256).any())
            use_ext = has_ext_rows and (rtk_state is not None or site_ext_gate is not None or alpha_ext < 0.9999)
            if use_ext:
                sg_sub = (
                    np.asarray(site_ext_gate, dtype=np.float32)[cols_idx][None, :]
                    if site_ext_gate is not None
                    else np.ones((1, len(cols_idx)), dtype=np.float32)
                )
                if rtk_state is not None and alpha_rtk_ext > 0.0:
                    l_sc_np = static_sc.detach().cpu().numpy().astype(np.float32)
                    d_rtk_y_all = _apply_pure_fit_erbb_rtk_readout_seed_frozen(
                        rna_z, int(ps.get("seed_idx_0", 0)), l_sc_np, rtk_state
                    )[:, cols_idx]
                    d_rtk_sh_all = (d_rtk_y_all / 0.25).astype(np.float32)
                else:
                    d_rtk_y_all = None
                    d_rtk_sh_all = None
                g_ood_all = (
                    _compute_pure_fit_lineage_ood_gate_frozen(rna_z, gids, ood_state)[:, None].astype(np.float32)
                    if ood_state is not None
                    else np.ones((n_rows, 1), dtype=np.float32)
                )
            else:
                sg_sub = None
                d_rtk_y_all = None
                d_rtk_sh_all = None
                g_ood_all = None

            has_cond = bool(lat["delta_c"].ne(0).any().item() or lat["c_film"].ne(0).any().item() or lat["du_cond"].ne(0).any().item())
            use_lin_film = model.lineage_encoder is not None
            dp_t_all = torch.from_numpy(dp).to(device)
            cols_t = torch.from_numpy(cols_idx).to(device)

            if per_seed:
                sf_s = np.empty((n_rows, n_out_sites), dtype=np.float32)
                sdsh_s = np.empty((n_rows, n_out_sites), dtype=np.float32)
                sd_s = np.empty((n_rows, n_out_sites), dtype=np.float32)
                sy_s = np.empty((n_rows, n_out_sites), dtype=np.float32)

            if h_anc is not None:
                dw_sub = ps["delta_w"][cols_idx]
                gv_sub = ps["gate_vec"][cols_idx]

            q_cast = None
            if model.config.residual_mode == "orth_rms" and float(model.config.residual_fraction) > 0.0 and l_basis_sc is not None:
                lf_cpu = l_basis_sc.detach().float().cpu()
                l_aug_cpu = torch.cat((lf_cpu, torch.ones((lf_cpu.shape[0], 1), dtype=torch.float32)), dim=1)
                q_cpu, _ = torch.linalg.qr(l_aug_cpu, mode="reduced")
                q_cast = q_cpu.to(device=device, dtype=torch.float32)

            for r0 in range(0, n_rows, batch_size):
                r1 = min(r0 + batch_size, n_rows)
                d_st = torch.matmul(lat["u_steady"][r0:r1], static_sc.T)
                if has_cond:
                    dc_parts = []
                    for s0 in range(r0, r1, eff_film_chunk):
                        s1 = min(s0 + eff_film_chunk, r1)
                        cf_sub = lat["c_film"][s0:s1]
                        du_sub = lat["du_cond"][s0:s1]
                        us_sub = lat["u_steady"][s0:s1]
                        h_in = sb["shallow_c"].unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                        h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                        h2 = model.site_tower.attention.forward_all_sites(h1, sb["cond_pack"])
                        h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True)
                        l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True)
                        l_sc = l_c.index_select(1, sb["cond_pos_t"]).float()
                        delta_l = l_sc - sb["base_cond_sc"].unsqueeze(0)
                        if dl_offset is not None:
                            delta_l = delta_l - dl_offset
                        active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                        delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                        u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                        dc_parts.append(torch.matmul(du_sub, static_sc.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
                    d_co = torch.cat(dc_parts, dim=0)
                else:
                    d_co = torch.zeros_like(d_st)
                if lat["d_acute_sites_all"] is not None:
                    d_co = d_co + lat["d_acute_sites_all"][r0:r1]
                prog = d_st + d_co

                df_c = dp_t_all[r0:r1].index_select(1, scored_pids) * alpha_sc[None, :]
                if lat["dp_post_par_all"] is not None and beta_p_sc is not None:
                    df_c = df_c + lat["dp_post_par_all"][r0:r1].index_select(1, scored_pids) * beta_p_sc[None, :]
                f0_chunk = (f0_33k[r0:r1] if f0_33k is not None else self._f0_rows(rna_z, r0, r1)) if use_proj else f0_all[r0:r1]
                fn_c = torch.from_numpy(f0_chunk).to(device) + df_c

                res_raw = torch.matmul(lat["samp_res"][r0:r1], res_site_sc.T) / math.sqrt(model.config.hidden_dim)
                if q_cast is not None:
                    rho_res = float(model.config.residual_fraction) / (1.0 + float(model.config.residual_fraction))
                    r_orth = res_raw - (res_raw @ q_cast) @ q_cast.T
                    a_rms = prog.detach().square().mean(dim=-1, keepdim=True).sqrt()
                    r_rms = (r_orth.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    cap_res = rho_res * a_rms
                    sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
                    res_c = torch.where(a_rms > 1e-12, r_orth * sc_res, torch.zeros_like(res_raw))
                else:
                    res_c = self.C.bounded_residual(
                        prog, res_raw, model.config.residual_fraction, mode=model.config.residual_mode, l_basis=l_basis_sc
                    )
                dsh_c = prog + res_c

                fn_sub = fn_c.index_select(1, cols_t).cpu().numpy().astype(np.float32)
                dsh_sub = dsh_c.index_select(1, cols_t).cpu().numpy().astype(np.float32)

                if h_anc is not None:
                    d_dw_sub = ((h_anc[r0:r1] @ dw_sub.T) * gv_sub[None, :]).astype(np.float32)
                else:
                    d_dw_sub = np.zeros_like(dsh_sub)

                if use_ext:
                    is_b = is_ext[r0:r1]
                    go_b = g_ood_all[r0:r1]
                    f0_sub = f0_chunk[:, cols_idx].astype(np.float32)
                    rtk_y_b = d_rtk_y_all[r0:r1] if d_rtk_y_all is not None else 0.0
                    rtk_sh_b = d_rtk_sh_all[r0:r1] if d_rtk_sh_all is not None else 0.0
                    dsh_raw = dsh_sub
                    dsh_out = (dsh_raw + is_b * rtk_sh_b).astype(np.float32)
                    d_nn_in = (g_dsh * dsh_raw + g_dw * d_dw_sub).astype(np.float32)
                    d_ext_gm = (sg_sub * (alpha_ext * (g_dsh * dsh_raw + alpha_dw_ext * g_dw * d_dw_sub) + alpha_rtk_ext * rtk_y_b)).astype(np.float32)
                    d_gated = (is_b * d_ext_gm + (1.0 - is_b) * d_nn_in).astype(np.float32)
                    fn_sub = (is_b * (f0_sub + go_b * (fn_sub - f0_sub)) + (1.0 - is_b) * fn_sub).astype(np.float32)
                    d_eff = (is_b * (go_b * d_ext_gm) + (1.0 - is_b) * d_nn_in).astype(np.float32)
                else:
                    dsh_out = dsh_sub
                    d_gated = (g_dsh * dsh_sub + g_dw * d_dw_sub).astype(np.float32)
                    d_eff = d_gated
                y_sub = (fn_sub + d_eff).astype(np.float32)
                if use_proj:
                    proj_t_dev = torch.from_numpy(proj_mat_T).to(device)
                    f_acc[r0:r1] += (torch.from_numpy(fn_sub).to(device) @ proj_t_dev).cpu().numpy() / n_seeds
                    dsh_acc[r0:r1] += (torch.from_numpy(dsh_out).to(device) @ proj_t_dev).cpu().numpy() / n_seeds
                    d_acc[r0:r1] += (torch.from_numpy(d_eff).to(device) @ proj_t_dev).cpu().numpy() / n_seeds
                    y_acc[r0:r1] += (torch.from_numpy(y_sub).to(device) @ proj_t_dev).cpu().numpy() / n_seeds
                else:
                    f_acc[r0:r1] += fn_sub / n_seeds
                    dsh_acc[r0:r1] += dsh_out / n_seeds
                    d_acc[r0:r1] += d_eff / n_seeds
                    y_acc[r0:r1] += y_sub / n_seeds
                if per_seed:
                    sf_s[r0:r1] = fn_sub
                    sdsh_s[r0:r1] = dsh_out
                    sd_s[r0:r1] = d_eff
                    sy_s[r0:r1] = y_sub

            if per_seed:
                seed_outputs.append({"F": sf_s, "D_shared": sdsh_s, "D": sd_s, "Y": sy_s})
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        out: Dict[str, Any] = {
            "emb_256": emb_acc,
            "Usteady": u_acc,
            "deltaU": du_acc,
        }
        if e_acc is not None:
            out["E"] = e_acc
            out["P_pathway"] = p_pathway_acc
        if materialize_sites:
            out["F0"] = f0_proj if use_proj else f0_all[:, cols_idx].astype(np.float32)
            out["F"] = f_acc
            out["D_shared"] = dsh_acc
            out["D"] = d_acc
            out["Y"] = y_acc
            if per_seed:
                out["per_seed"] = seed_outputs
        return out

    @torch.no_grad()
    def _ensure_catalogue_sb(self, sb: Dict[str, Any]) -> None:
        if all(k in sb for k in ("pack", "static_full", "shallow_full", "int_t")):
            return
        model = sb["model"]
        device = next(model.parameters()).device
        ds = self.ds
        cfg = model.config
        pack = self.C.ParentBucketPack(
            torch.from_numpy(ds.catalogue_parent_ids), ds.geometry_pairs, ds.geometry_distances
        ).to(device)
        loc_t = torch.from_numpy(ds.local_site_feat).to(device)
        int_t = torch.from_numpy(ds.intra_site_feat).to(device)
        pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
        if model.site_tower.esm2_adapter is not None and cfg.esm2_layer != "L33":
            from shared_program.switches import load_esm2_midlayer_features
            fit_obs_cols = np.flatnonzero(ds.fit_mask.any(axis=0))
            fit_cat_idx = ds.scored_site_indices[fit_obs_cols]
            esm2_z_np, _, _ = load_esm2_midlayer_features(
                self.ws, cfg.esm2_cache_dir, cfg.esm2_layer, fit_cat_idx, ds.catalogue_parent_ids
            )
            non_esm_loc_t = torch.from_numpy(ds.local_site_feat[:, :501].copy()).to(device)
            non_esm_int_t = torch.from_numpy(ds.intra_site_feat[:, :501].copy()).to(device)
            esm2_z_t = torch.from_numpy(esm2_z_np).to(device)
            loc_t, int_t, _ = model.site_tower.esm2_adapter(
                non_esm_loc_t, non_esm_int_t, esm2_z_t, pack.parent_ids, pack.parent_counts, pack.parent_multi
            )
            del non_esm_loc_t, non_esm_int_t, esm2_z_t
        shallow_full = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack.parent_ids)
        zero_c1 = shallow_full.new_zeros((1, cfg.condition_dim))
        h1_0, _ = model.site_tower.film1(shallow_full.unsqueeze(0), zero_c1, enabled=True)
        h2_0 = model.site_tower.attention.forward_all_sites(h1_0, pack)
        h2_0, _ = model.site_tower.film2(h2_0, zero_c1, enabled=True)
        common_full, intra_full = model.site_tower.split_full_catalogue(
            model.site_tower.common_head(h2_0[0]), model.site_tower.intra_head(h2_0[0]), pack
        )
        static_full = common_full + model.site_tower.tau_div * intra_full
        del loc_t, pctx_t, h1_0, h2_0, common_full, intra_full
        if device.type == "cuda":
            torch.cuda.empty_cache()
        sb["pack"] = pack
        sb["static_full"] = static_full
        sb["shallow_full"] = shallow_full
        sb["int_t"] = int_t

    @torch.no_grad()
    def decode_catalogue_sites(
        self,
        rna_z: np.ndarray,
        group_ids: np.ndarray,
        cand_site_keys: Sequence[str],
        *,
        f0_sub: Optional[np.ndarray] = None,
        priors_dp: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        use_fit_ref: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Decode arbitrary human catalogue phosphosites (133k+ universe) via decode_catalogue_sites_seed."""
        from shared_program.final_release_guard import decode_catalogue_sites_seed
        if not hasattr(self, "_cat_lookup"):
            stat_npz = np.load(
                _scp2000_interm_path(self.ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz"),
                allow_pickle=False,
            )
            cat_keys = stat_npz["site_keys"].astype(str)
            self._cat_lookup = {str(k): i for i, k in enumerate(cat_keys)}
        cat_lookup = self._cat_lookup
        cand_keys_str = [str(k) for k in cand_site_keys]
        found_mask = np.array([k in cat_lookup for k in cand_keys_str], dtype=bool)
        if not found_mask.any():
            raise ValueError("None of cand_site_keys exist in catalogue static_inputs.npz")
        cand_idx_found = np.array([cat_lookup[k] for k, ok in zip(cand_keys_str, found_mask) if ok], dtype=np.int64)
        gids = np.asarray(group_ids, dtype=np.int64)
        if priors_dp is None:
            pri, dp = self._build_priors_and_dp_frozen(rna_z)
        else:
            pri, dp = priors_dp
        scored_pids_cat = self.ds.catalogue_parent_ids
        if f0_sub is None:
            f0_use = dp[:, scored_pids_cat[cand_idx_found]].astype(np.float32)
        else:
            f0_use = np.asarray(f0_sub, dtype=np.float32)[:, found_mask]

        # Enforce B=1 == B=N inside decode_catalogue_sites_seed: preserve known FIT group IDs,
        # and assign unique unseen IDs (>= 10000) to unseen rows so q_cnt == 1 and zero batch pooling triggers.
        fit_gid_set = set(int(g) for g in np.unique(self.ds.fit_group_ids).tolist())
        gids_frozen = gids.copy()
        next_unseen_gid = max(10000, int(gids.max()) + 1 if len(gids) else 10000)
        for row_i in range(len(gids_frozen)):
            if int(gids_frozen[row_i]) not in fit_gid_set:
                gids_frozen[row_i] = next_unseen_gid
                next_unseen_gid += 1

        y_seeds, d_seeds, f_seeds = [], [], []
        for ps in self.seeds:
            self._ensure_catalogue_sb(ps["base_sb"])
            dec = decode_catalogue_sites_seed(
                ps["base_sb"], self.ds, rna_z, pri, dp, f0_use, gids_frozen, cand_idx_found,
                ref_rna=self.ds.fit_rna,
                ref_priors=self.ds.fit_priors,
                ref_group_ids=self.ds.fit_group_ids,
                gamma_dsh=float(ps["gamma_nn_dsh"]),
            )
            y_seeds.append(dec["Y"])
            d_seeds.append(dec["D"])
            f_seeds.append(dec["F"])
        n_rows = len(rna_z)
        n_cand = len(cand_keys_str)
        out_y = np.full((n_rows, n_cand), np.nan, dtype=np.float32)
        out_d = np.full((n_rows, n_cand), np.nan, dtype=np.float32)
        out_f = np.full((n_rows, n_cand), np.nan, dtype=np.float32)
        out_y[:, found_mask] = np.mean(y_seeds, axis=0).astype(np.float32)
        out_d[:, found_mask] = np.mean(d_seeds, axis=0).astype(np.float32)
        out_f[:, found_mask] = np.mean(f_seeds, axis=0).astype(np.float32)
        return {"Y": out_y, "D_shared": out_d, "F": out_f, "found_mask": found_mask}
