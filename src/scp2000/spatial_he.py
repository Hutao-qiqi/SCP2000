"""Extract histology tile embeddings and integrate conditional spatial flow ODEs to map H&E images onto transcriptomic expectations.

Loads spatial configuration, verifies flow checkpoint checksums, normalizes RGB tiles, instantiates the vision transformer backbone, and computes per-tile Monte Carlo expectations and dispersion under strict tolerance checks. This bridges tissue morphology to downstream spatially resolved phosphoproteome inference."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union
import warnings

import numpy as np
import torch
from torch import Tensor, nn
import yaml

from .bundle import DEFAULT_PHOENIX_FLOW_SHA256, verify_bundle_sha256
from .manifest import get_repo_root

PHOENIX_FLOW_ENV_VAR = "SCP2000_PHOENIX_FLOW_PATH"
SPATIAL_CONFIG_ENV_VAR = "SCP2000_SPATIAL_CONFIG_PATH"
_DEFAULT_SPATIAL_CONFIG: Dict[str, Any] = {
    "backbone": {
        "library": "timm",
        "model_name": "vit_giant_patch14_reg4_dinov2",
        "img_size": 224,
        "embed_dim": 1536,
        "num_heads": 24,
        "mlp_layer": "swiglu_packed_gate_first",
        "image_mean": [0.707223, 0.578729, 0.703617],
        "image_std": [0.211883, 0.230117, 0.177517],
    },
    "upstream_flow_projection": {
        "huggingface_repo": "peng-lab/phoenix",
        "checkpoint_filename": "flow_model.pth",
        "sha256": DEFAULT_PHOENIX_FLOW_SHA256,
        "spatial_reference_stats_filename": "stats_table.npz",
        "ode_solver": "rk4",
        "rk4_steps": 4,
        "adaptive_rtol": 1e-5,
        "adaptive_atol": 1e-5,
        "max_allowed_tolerance": 1e-3,
        "mc_samples_default": 8,
        "report_mc_sampling_variance": True,
        "cross_tile_mixing_in_flow": False,
    },
}


def load_spatial_phoenix_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load `configs/spatial_phoenix.yaml` (or explicit / `SCP2000_SPATIAL_CONFIG_PATH` override)."""
    if config_path is not None:
        p = Path(config_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Spatial Phoenix config not found: {p}")
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        return dict(loaded) if isinstance(loaded, Mapping) else dict(_DEFAULT_SPATIAL_CONFIG)

    env_cfg = os.environ.get(SPATIAL_CONFIG_ENV_VAR, "").strip()
    if env_cfg:
        p = Path(env_cfg).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Spatial Phoenix config not found at {SPATIAL_CONFIG_ENV_VAR}={p}")
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        return dict(loaded) if isinstance(loaded, Mapping) else dict(_DEFAULT_SPATIAL_CONFIG)

    repo_cfg = get_repo_root() / "configs" / "spatial_phoenix.yaml"
    if repo_cfg.is_file():
        loaded = yaml.safe_load(repo_cfg.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            return dict(loaded)

    return {k: dict(v) if isinstance(v, Mapping) else v for k, v in _DEFAULT_SPATIAL_CONFIG.items()}


def _load_import_time_spatial_config() -> Dict[str, Any]:
    try:
        return load_spatial_phoenix_config()
    except (FileNotFoundError, OSError, yaml.YAMLError):
        return {k: dict(v) if isinstance(v, Mapping) else v for k, v in _DEFAULT_SPATIAL_CONFIG.items()}


_SPATIAL_CFG = _load_import_time_spatial_config()
_BACKBONE_CFG = _SPATIAL_CFG.get("backbone", {}) if isinstance(_SPATIAL_CFG.get("backbone"), Mapping) else {}
_FLOW_CFG = (
    _SPATIAL_CFG.get("upstream_flow_projection", {})
    if isinstance(_SPATIAL_CFG.get("upstream_flow_projection"), Mapping)
    else {}
)

HISTOPATHOLOGY_IMG_MEAN = tuple(float(v) for v in _BACKBONE_CFG.get("image_mean", (0.707223, 0.578729, 0.703617)))
HISTOPATHOLOGY_IMG_STD = tuple(float(v) for v in _BACKBONE_CFG.get("image_std", (0.211883, 0.230117, 0.177517)))
OFFICIAL_TIMM_MODEL_NAME = str(_BACKBONE_CFG.get("model_name", "vit_giant_patch14_reg4_dinov2"))
DEFAULT_PHOENIX_FLOW_FILENAME = str(_FLOW_CFG.get("checkpoint_filename", "flow_model.pth"))
DEFAULT_ODE_SOLVER = str(_FLOW_CFG.get("ode_solver", "rk4"))

MAX_ALLOWED_ODE_TOLERANCE = float(_FLOW_CFG.get("max_allowed_tolerance", 1e-3))
DEFAULT_ADAPTIVE_ODE_TOLERANCE = float(_FLOW_CFG.get("adaptive_rtol", 1e-5))
DEFAULT_RK4_STEPS = int(_FLOW_CFG.get("rk4_steps", 4))
FALLBACK_RK4_STEPS = 32
DEFAULT_MC_DRAWS = int(_FLOW_CFG.get("mc_samples_default", 8))


@dataclass(frozen=True)
class SpatialFlowReadout:
    """Per-tile conditional expectation and Monte Carlo sampling dispersion from H&E flow integration."""

    mean_counts: np.ndarray
    std_counts: np.ndarray
    sem_counts: np.ndarray
    mean_log1p: np.ndarray
    std_log1p: np.ndarray
    mc_draws: int
    solver: str
    n_steps: int
    rtol: float
    atol: float


def build_official_dinov2_vitg(pretrained: bool = True, depth: Optional[int] = None) -> nn.Module:
    """Instantiate the official `timm` `vit_giant_patch14_reg4_dinov2` encoder (1,536-dim, gate-first SwiGLU)."""
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "Spatial H&E inference requires `timm>=1.0.3`. Install with `pip install 'scp2000[spatial]'`."
        ) from exc

    kwargs = {
        "pretrained": pretrained,
        "img_size": 224,
        "num_classes": 0,
        "global_pool": "token",
        "init_values": 1e-5,
        "dynamic_img_size": False,
    }
    if depth is not None:
        kwargs["depth"] = int(depth)
    model = timm.create_model(OFFICIAL_TIMM_MODEL_NAME, **kwargs)
    model.eval()
    return model


def resolve_phoenix_flow_path(
    flow_ckpt_path: Optional[Union[str, Path]] = None,
    *,
    root: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve upstream Phoenix spatial flow checkpoint path."""
    explicit_root = root is not None
    eff_root = Path(root or os.environ.get("SCP2000_DATA_ROOT", "."))

    def _resolve_rel(raw: Union[str, Path]) -> Path:
        p = Path(raw).expanduser()
        if p.is_absolute():
            return p
        if not explicit_root:
            return p if p.exists() else (eff_root / p)
        cand = eff_root / p
        return cand if cand.exists() else (p if p.exists() else cand)

    if flow_ckpt_path is not None and str(flow_ckpt_path).strip():
        return _resolve_rel(flow_ckpt_path)

    env_val = os.environ.get(PHOENIX_FLOW_ENV_VAR, "").strip()
    if env_val:
        return _resolve_rel(env_val)

    cfg = load_spatial_phoenix_config(config_path)
    flow_cfg = cfg.get("upstream_flow_projection", {})
    fname = str(
        flow_cfg.get("checkpoint_filename", DEFAULT_PHOENIX_FLOW_FILENAME)
        if isinstance(flow_cfg, Mapping)
        else DEFAULT_PHOENIX_FLOW_FILENAME
    )
    flat_cand = eff_root / fname
    if flat_cand.is_file():
        return flat_cand
    weights_cand = eff_root / "weights" / fname
    if weights_cand.is_file():
        return weights_cand
    return flat_cand


def verify_spatial_flow_checkpoint(
    flow_ckpt_path: Optional[Union[str, Path]] = None,
    expected_sha256: Optional[str] = None,
    *,
    config_path: Optional[Union[str, Path]] = None,
) -> str:
    """Verify the conditional spatial flow checkpoint SHA-256 before loading."""
    resolved = resolve_phoenix_flow_path(flow_ckpt_path, config_path=config_path)
    exp_sha = expected_sha256
    if exp_sha is None or not str(exp_sha).strip():
        cfg = load_spatial_phoenix_config(config_path)
        flow_cfg = cfg.get("upstream_flow_projection", {})
        cfg_sha = str(flow_cfg.get("sha256", "") if isinstance(flow_cfg, Mapping) else "").strip()
        exp_sha = cfg_sha or DEFAULT_PHOENIX_FLOW_SHA256
    return verify_bundle_sha256(resolved, expected_sha256=exp_sha)


def normalize_he_tiles_uint8(tiles_nhwc_uint8: np.ndarray) -> Tensor:
    """Convert `[N, 224, 224, 3]` uint8 RGB H&E tiles into normalized `[N, 3, 224, 224]` float32 tensors."""
    arr = np.asarray(tiles_nhwc_uint8, dtype=np.float32) / 255.0
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected [N, H, W, 3] RGB tile batch, got {arr.shape}")
    chw = np.transpose(arr, (0, 3, 1, 2))
    mean = np.asarray(HISTOPATHOLOGY_IMG_MEAN, dtype=np.float32)[None, :, None, None]
    std = np.asarray(HISTOPATHOLOGY_IMG_STD, dtype=np.float32)[None, :, None, None]
    return torch.from_numpy((chw - mean) / std)


def _validate_ode_tolerances(rtol: float, atol: float) -> None:
    if not (math.isfinite(rtol) and math.isfinite(atol)) or rtol <= 0.0 or atol <= 0.0:
        raise ValueError(f"ODE tolerances must be positive finite numbers, got rtol={rtol}, atol={atol}")
    if rtol > MAX_ALLOWED_ODE_TOLERANCE or atol > MAX_ALLOWED_ODE_TOLERANCE:
        raise ValueError(
            f"Loose ODE solver tolerances (rtol={rtol}, atol={atol} > {MAX_ALLOWED_ODE_TOLERANCE:g}) "
            "introduce trajectory truncation jitter and are rejected; use solver='rk4' (n_steps>=4) "
            "or adaptive tolerances <= 1e-5."
        )


def _resolve_dopri5_backend() -> str:
    try:
        import torchdiffeq  # noqa: F401
        return "torchdiffeq"
    except ImportError:
        pass
    try:
        import zuko.utils  # noqa: F401
        return "zuko"
    except ImportError:
        return "rk4_fallback_32step"


@torch.no_grad()
def _integrate_conditional_flow_ode_with_meta(
    velocity_fn: Callable[[float, Tensor], Tensor],
    x0: Tensor,
    *,
    solver: str = "rk4",
    n_steps: int = DEFAULT_RK4_STEPS,
    rtol: float = DEFAULT_ADAPTIVE_ODE_TOLERANCE,
    atol: float = DEFAULT_ADAPTIVE_ODE_TOLERANCE,
    warn_on_fallback: bool = True,
) -> Tuple[Tensor, str, int]:
    _validate_ode_tolerances(rtol=float(rtol), atol=float(atol))
    solver_key = solver.strip().lower()
    x = x0.to(dtype=torch.float32)

    if solver_key in ("rk4", "rk4_fallback_32step"):
        steps = int(n_steps)
        if steps < 4:
            raise ValueError(f"RK4 integration requires n_steps >= 4, got {steps}")
        dt = 1.0 / float(steps)
        for s in range(steps):
            t0 = s * dt
            k1 = velocity_fn(t0, x).float()
            k2 = velocity_fn(t0 + 0.5 * dt, x + 0.5 * dt * k1).float()
            k3 = velocity_fn(t0 + 0.5 * dt, x + 0.5 * dt * k2).float()
            k4 = velocity_fn(t0 + dt, x + dt * k3).float()
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x, solver_key, steps

    if solver_key == "dopri5":
        backend = _resolve_dopri5_backend()
        if backend == "torchdiffeq":
            from torchdiffeq import odeint as td_odeint

            t_span = torch.tensor([0.0, 1.0], device=x.device, dtype=torch.float32)
            traj = td_odeint(
                lambda t_scalar, state: velocity_fn(float(t_scalar.item()), state).float(),
                x,
                t_span,
                method="dopri5",
                rtol=float(rtol),
                atol=float(atol),
            )
            return traj[-1].float(), "dopri5", 0
        if backend == "zuko":
            from zuko.utils import odeint as zuko_odeint

            out = zuko_odeint(
                lambda t_val, state: velocity_fn(float(t_val), state).float(),
                x,
                0.0,
                1.0,
                phi=(),
                rtol=float(rtol),
                atol=float(atol),
            ).float()
            return out, "dopri5", 0

        fb_steps = max(FALLBACK_RK4_STEPS, int(n_steps))
        if warn_on_fallback:
            warnings.warn(
                f"Adaptive ODE solver 'dopri5' requested, but neither 'torchdiffeq' nor 'zuko' is installed; "
                f"falling back to fixed {fb_steps}-step RK4 ('rk4_fallback_32step'). "
                "Install `pip install 'scp2000[spatial]'` for adaptive Dormand-Prince integration.",
                RuntimeWarning,
                stacklevel=3,
            )
        return _integrate_conditional_flow_ode_with_meta(
            velocity_fn,
            x,
            solver="rk4_fallback_32step",
            n_steps=fb_steps,
            rtol=rtol,
            atol=atol,
            warn_on_fallback=False,
        )

    raise ValueError(f"Unsupported ODE solver '{solver}'; expected 'rk4' or 'dopri5'.")


@torch.no_grad()
def integrate_conditional_flow_ode(
    velocity_fn: Callable[[float, Tensor], Tensor],
    x0: Tensor,
    *,
    solver: str = "rk4",
    n_steps: int = DEFAULT_RK4_STEPS,
    rtol: float = DEFAULT_ADAPTIVE_ODE_TOLERANCE,
    atol: float = DEFAULT_ADAPTIVE_ODE_TOLERANCE,
) -> Tensor:
    """Integrate conditional flow matching ODE `dx/dt = v(t, x)` over `t in [0, 1]` in IEEE-754 float32.

    Hard-rejects loose solver tolerances (`> 1e-3`) that cause micro-grid lineage jitter.
    """
    out, _, _ = _integrate_conditional_flow_ode_with_meta(
        velocity_fn,
        x0,
        solver=solver,
        n_steps=n_steps,
        rtol=rtol,
        atol=atol,
        warn_on_fallback=True,
    )
    return out


@torch.no_grad()
def sample_tile_conditional_expectation(
    velocity_fn: Callable[[float, Tensor], Tensor],
    n_tiles: int,
    n_genes: int,
    *,
    mc_draws: int = DEFAULT_MC_DRAWS,
    solver: str = "rk4",
    n_steps: int = DEFAULT_RK4_STEPS,
    rtol: float = DEFAULT_ADAPTIVE_ODE_TOLERANCE,
    atol: float = DEFAULT_ADAPTIVE_ODE_TOLERANCE,
    base_seed: int = 42,
    tile_offset: int = 0,
    gene_mean: Optional[np.ndarray] = None,
    gene_std: Optional[np.ndarray] = None,
    max_log1p: float = 12.0,
    device: Optional[Union[str, torch.device]] = None,
) -> SpatialFlowReadout:
    """Estimate per-tile conditional expectation and Monte Carlo dispersion across `K` independent draws."""
    draws = int(mc_draws)
    if draws < 2:
        raise ValueError(
            f"mc_draws must be >= 2 (default {DEFAULT_MC_DRAWS}) so conditional expectation and "
            f"across-draw Monte Carlo variance are well-defined; got mc_draws={draws}."
        )
    if n_tiles <= 0 or n_genes <= 0:
        raise ValueError(f"n_tiles and n_genes must be positive, got ({n_tiles}, {n_genes})")

    _validate_ode_tolerances(rtol=float(rtol), atol=float(atol))
    dev = torch.device(device) if device is not None else torch.device("cpu")

    mu = np.zeros((1, n_genes), dtype=np.float32) if gene_mean is None else np.asarray(gene_mean, dtype=np.float32).reshape(1, n_genes)
    sd = np.ones((1, n_genes), dtype=np.float32) if gene_std is None else np.asarray(gene_std, dtype=np.float32).reshape(1, n_genes)

    draw_counts = np.empty((draws, n_tiles, n_genes), dtype=np.float32)
    draw_log1p = np.empty((draws, n_tiles, n_genes), dtype=np.float32)
    eff_solver = solver.strip().lower()
    eff_steps = int(n_steps)

    for m_i in range(draws):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(base_seed) + m_i * 100003 + int(tile_offset))
        noise = torch.randn((n_tiles, n_genes, 1), generator=gen, device=dev, dtype=torch.float32)
        g_out, eff_solver, eff_steps = _integrate_conditional_flow_ode_with_meta(
            velocity_fn,
            noise,
            solver=solver,
            n_steps=n_steps,
            rtol=rtol,
            atol=atol,
            warn_on_fallback=(m_i == 0),
        )
        g_np = g_out.float().squeeze(-1).detach().cpu().numpy()
        lp = np.clip(np.clip(g_np, 0.0, None) * sd + mu, 0.0, float(max_log1p)).astype(np.float32)
        cnt = np.expm1(lp).astype(np.float32)
        draw_log1p[m_i] = lp
        draw_counts[m_i] = cnt

    mean_cnt = draw_counts.mean(axis=0, dtype=np.float64).astype(np.float32)
    std_cnt = draw_counts.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
    sem_cnt = (std_cnt / math.sqrt(float(draws))).astype(np.float32)

    mean_lp = draw_log1p.mean(axis=0, dtype=np.float64).astype(np.float32)
    std_lp = draw_log1p.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)

    return SpatialFlowReadout(
        mean_counts=mean_cnt,
        std_counts=std_cnt,
        sem_counts=sem_cnt,
        mean_log1p=mean_lp,
        std_log1p=std_lp,
        mc_draws=draws,
        solver=eff_solver,
        n_steps=eff_steps,
        rtol=float(rtol),
        atol=float(atol),
    )
