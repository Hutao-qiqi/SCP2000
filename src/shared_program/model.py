"""Define the steady-state human shared-program prototype and reusable neural blocks.

Provides site-feature and condition-prior containers, exact-zero condition maps,
zero-initialized FiLM modulation, parent-restricted self-attention, content-based
site towers, orthonormal residual bounding, and a training-only state bridge
without opening files. Preserves shared architectural invariants for modeling
site-specific human phosphorylation responses beyond bulk protein abundance.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Dict, Mapping, Optional, Tuple
import weakref

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from pathlib import Path
try:
    from .soft_checks import check as soft_check
except ImportError:  # module loaded by file path, outside the package
    import importlib.util as _soft_util
    _soft_spec = _soft_util.spec_from_file_location("shared_program_soft_checks",
                                                    Path(__file__).with_name("soft_checks.py"))
    _soft_mod = _soft_util.module_from_spec(_soft_spec)
    _soft_spec.loader.exec_module(_soft_mod)
    soft_check = _soft_mod.check


SITE_WIDTHS = {"site_context": 63, "masked_llr": 7, "kinase404": 404,
               "af27": 27, "esm2": 1280}
MODES = frozenset(("tissue", "single_lineage"))
ANCHOR_FOR_MODE = {"tissue": "study", "single_lineage": "lineage"}
HUMAN_SITE_COUNT = 133113
HUMAN_PARENT_COUNT = 9989
PATHWAY_WIDTH = 305


def _matrix(name: str, value: Tensor, shape: Tuple[int, int]) -> None:
    if not isinstance(value, Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not value.is_floating_point():
        raise ValueError(f"{name} must contain floating-point values")
    nonfinite = int((~torch.isfinite(value)).sum())
    soft_check(f"model.finite.{name}", nonfinite == 0, value=nonfinite, detail="non-finite entries")


def _ids(name: str, value: Tensor, size: int) -> None:
    if value.ndim != 1 or value.shape[0] != size or value.dtype != torch.long:
        raise ValueError(f"{name} must be a length-{size} int64 vector")


def _mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError("mode must be explicitly tissue or single_lineage")


def group_sites_by_parent(parent_ids: Tensor):
    """Group once while preserving the input site order inside every parent.

    Stable sorting costs O(S log S); subsequent groups are views of that index
    vector.  No group rescans the full S-site axis.  Only small group metadata
    crosses to the host once, rather than synchronising once per site/parent.
    """
    order = torch.argsort(parent_ids, stable=True)
    parents, counts = torch.unique_consecutive(parent_ids.index_select(0, order),
                                               return_counts=True)
    groups = torch.split(order, counts.detach().cpu().tolist())
    return tuple(zip(parents.detach().cpu().tolist(), groups))


@dataclass(frozen=True)
class SiteFeatures:
    """Per-site static sequence, motif, structural, and parent-level content features."""

    site_context: Tensor
    masked_llr: Tensor
    kinase404: Tensor
    af27: Tensor
    esm2: Tensor
    parent_ids: Tensor
    catalogue_indices: Optional[Tensor] = None
    # Full-sequence ESM2_L33 parent statistics are shared by every site on a
    # protein. These are content features, never free parent-ID parameters.
    parent_pool_mean: Optional[Tensor] = None
    parent_pool_std: Optional[Tensor] = None

    def validate(self) -> int:
        count = self.site_context.shape[0]
        if count < 1:
            raise ValueError("A site batch cannot be empty")
        for name, width in SITE_WIDTHS.items():
            _matrix(name, getattr(self, name), (count, width))
        _ids("parent_ids", self.parent_ids, count)
        if bool((self.parent_ids < 0).any()):
            raise ValueError("parent_ids index the supplied protein axis")
        reference = self.site_context
        for name in SITE_WIDTHS:
            value = getattr(self, name)
            if value.device != reference.device or value.dtype != reference.dtype:
                raise ValueError("All site feature tensors must share device and dtype")
        if self.parent_ids.device != reference.device:
            raise ValueError("parent_ids must be on the site feature device")
        if (self.parent_pool_mean is None) != (self.parent_pool_std is None):
            raise ValueError("Full parent ESM2 mean and std must be supplied together")
        if self.parent_pool_mean is not None:
            count_parents = self.parent_pool_mean.shape[0]
            if count_parents < 1 or int(self.parent_ids.max()) >= count_parents:
                raise ValueError("Full parent pool does not cover the site parent axis")
            for name in ("parent_pool_mean", "parent_pool_std"):
                value = getattr(self, name)
                _matrix(name, value, (count_parents, 1280))
                if value.device != reference.device or value.dtype != reference.dtype:
                    raise ValueError("Full parent pool must share site device and dtype")
        return count


@dataclass(frozen=True)
class ConditionPriors:
    """Authentic RNA-derived pathway and CORUM inputs aligned to the RNA rows."""
    pathway: Tensor
    corum: Tensor


@dataclass(frozen=True)
class AnchorReference:
    """Reader-certified references, already restricted to the allowed split."""
    rna: Tensor
    group_ids: Tensor
    mode: str
    priors: Optional[ConditionPriors] = None
    route: Optional[str] = None

    @property
    def resolved_route(self) -> str:
        return self.route if self.route is not None else ANCHOR_FOR_MODE[self.mode]


@dataclass(frozen=True)
class ParentGeometry:
    """Actual Angstrom distances in the exact selected-site group order.

    Unknown distances may be NaN; they contribute no spatial bias. Synthetic
    geometry is permissible in engineering tests only, not production evidence.
    """
    site_indices: Tensor
    distances: Tensor

    def validate(self, indices: Tensor) -> None:
        _ids("geometry.site_indices", self.site_indices, indices.numel())
        if not torch.equal(self.site_indices.to(indices.device), indices):
            raise ValueError("Geometry site order differs from the parent group")
        size = indices.numel()
        if tuple(self.distances.shape) != (size, size):
            raise ValueError("Geometry must be a within-parent distance matrix")
        if not self.distances.is_floating_point():
            raise ValueError("Distances must be floating point Angstrom values")
        finite = torch.isfinite(self.distances)
        if bool(torch.isinf(self.distances).any()) or bool((self.distances[finite] < 0).any()):
            raise ValueError("Distances must be nonnegative or explicitly missing")
        if not torch.equal(finite, finite.T):
            raise ValueError("Distance missingness must be symmetric")
        safe = torch.nan_to_num(self.distances, nan=0.0)
        if not torch.allclose(safe, safe.T, rtol=1e-5, atol=1e-5):
            raise ValueError("Within-parent distances must be symmetric")


@dataclass(frozen=True)
class Interventions:
    """Structural ablations; this interface never accepts measured loadings."""
    film_layers: Tuple[bool, bool, bool] = (True, True, True)
    zero_condition: bool = False
    zero_static_loadings: bool = False
    disable_residual: bool = False

    def validate(self) -> None:
        if len(self.film_layers) != 3 or any(type(x) is not bool for x in self.film_layers):
            raise ValueError("Exactly three boolean FiLM switches are required")


@dataclass
class ProgramOutput:
    F0: Tensor
    deltaF: Tensor
    Fnew: Tensor
    Dsteady: Tensor
    Dcondition: Tensor
    program: Tensor
    residual_raw: Tensor
    residual: Tensor
    D: Tensor
    yhat: Tensor
    Usteady: Tensor
    deltaU: Tensor
    delta_condition: Tensor
    anchor_valid: Tensor
    alpha_s: Tensor
    budget: Dict[str, Tensor]
    film_modulation: Dict[str, Tensor]
    Dsteady_parent: Tensor
    Dsteady_intra: Tensor
    tau_div: Tensor
    Lstatic: Optional[Tensor] = None
    deltaL: Optional[Tensor] = None
    Lparent: Optional[Tensor] = None
    Lintra: Optional[Tensor] = None

    def residual_views(self) -> Dict[str, Tensor]:
        """Prediction-side accounts for a scorer using matched target accounts.

        The scorer must also subtract the same F0/Fnew from its target and use
        identical masks/gallery populations for the two NIR definitions.
        """
        return {"without_F0": self.D + self.deltaF, "without_Fnew": self.D}


class ExpressionConditionEncoder(nn.Module):
    def __init__(self, rna_dim: int, condition_dim: int = 256, *, corum_dim: Optional[int] = None):
        super().__init__()
        if rna_dim < 1 or condition_dim != 256:
            raise ValueError("RNA width must be positive and condition width must be 256")
        self.rna_dim = rna_dim
        self.rna_norm = nn.LayerNorm(rna_dim)
        self.rna_skip = nn.Linear(rna_dim, condition_dim)
        self.network = nn.Sequential(nn.Linear(rna_dim, 256),
                                     nn.GELU(), nn.Linear(256, condition_dim))
        self.out_norm = nn.LayerNorm(condition_dim)
        if corum_dim is not None and corum_dim < 1:
            raise ValueError("CORUM width must be positive for the dual-stream encoder")
        self.corum_dim = corum_dim
        if corum_dim is not None:
            self.prior_network = nn.Sequential(nn.Linear(PATHWAY_WIDTH + corum_dim, 256), nn.GELU())
            self.merge = nn.Sequential(nn.Linear(512, condition_dim), nn.LayerNorm(condition_dim))

    def rna_embedding(self, rna: Tensor) -> Tensor:
        _matrix("rna", rna, (rna.shape[0], self.rna_dim))
        normed = self.rna_norm(rna)
        return self.out_norm(self.rna_skip(normed) + 0.35 * self.network(normed))

    def _condition_embedding(self, embedding: Tensor, priors: Optional[ConditionPriors]) -> Tensor:
        if self.corum_dim is None:
            if priors is not None:
                raise ValueError("The encoder is not configured for pathway and CORUM inputs")
            return embedding
        if priors is None:
            raise ValueError("Condition encoding requires both authentic pathway305 and CORUM inputs")
        _matrix("pathway prior", priors.pathway, (embedding.shape[0], PATHWAY_WIDTH))
        _matrix("CORUM prior", priors.corum, (embedding.shape[0], self.corum_dim))
        if any(value.device != embedding.device or value.dtype != embedding.dtype
               for value in (priors.pathway, priors.corum)):
            raise ValueError("Biological priors and RNA must share device and dtype")
        prior_feat = self.prior_network(torch.cat((priors.pathway, priors.corum), dim=1))
        return embedding + 0.25 * self.merge(torch.cat((embedding, prior_feat), dim=1))

    def forward(self, rna: Tensor, condition_priors: Optional[ConditionPriors] = None) -> Tensor:
        return self._condition_embedding(self.rna_embedding(rna), condition_priors)

    def anchored(self, rna: Tensor, *, mode: str, sample_groups: Optional[Tensor],
                 reference: Optional[AnchorReference],
                 condition_priors: Optional[ConditionPriors] = None) -> Tuple[Tensor, Tensor, Tensor]:
        _mode(mode)
        embedding = self.rna_embedding(rna)
        valid = torch.zeros(rna.shape[0], dtype=torch.bool, device=rna.device)
        if reference is None:
            if condition_priors is not None:
                raise ValueError("Condition priors require an explicit reference route")
            return embedding, torch.zeros_like(embedding), valid
        if reference.mode != mode:
            raise ValueError("Tissue and single-lineage anchor references cannot be mixed")
        route = reference.resolved_route
        if route not in (ANCHOR_FOR_MODE[mode], "control"):
            raise ValueError("Anchor routing differs from the declared study, lineage or paired-control scenario")
        if sample_groups is None:
            raise ValueError("Sample groups are required when anchor references are supplied")
        _ids("sample_groups", sample_groups, rna.shape[0])
        _ids("reference.group_ids", reference.group_ids, reference.rna.shape[0])
        if (reference.rna.device != rna.device or sample_groups.device != rna.device or
                reference.group_ids.device != rna.device):
            raise ValueError("RNA and anchor references must share their device")
        if reference.rna.shape[0] == 0:
            if route == "control":
                raise ValueError("Paired-control routing requires authenticated control RNA")
            return embedding, torch.zeros_like(embedding), valid
        conditional = self._condition_embedding(embedding, condition_priors)
        encoded_reference = self(reference.rna, reference.priors)
        anchor = torch.zeros_like(embedding)
        exact_control = torch.zeros_like(valid)
        for group in torch.unique(sample_groups, sorted=True):
            rows = sample_groups == group
            refs = reference.group_ids == group
            if route == "control" and int(refs.sum()) != 1:
                raise ValueError("Every paired-control group requires exactly one matched control RNA")
            if bool(refs.any()):
                anchor[rows] = encoded_reference[refs].mean(dim=0)
                valid[rows] = True
                if route == "control":
                    same = rna[rows].eq(reference.rna[refs]).all(dim=1)
                    if condition_priors is not None:
                        same &= condition_priors.pathway[rows].eq(reference.priors.pathway[refs]).all(dim=1)
                        same &= condition_priors.corum[rows].eq(reference.priors.corum[refs]).all(dim=1)
                    exact_control[rows] = same
        difference = torch.where((valid & ~exact_control)[:, None], conditional - anchor,
                                 torch.zeros_like(embedding))
        return embedding, difference, valid


class ExactZeroConditionMap(nn.Module):
    """f(c)-f(0), including after bias updates; initial output is exactly zero."""
    def __init__(self, output_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden = nn.Linear(256, hidden_dim)
        self.last = nn.Linear(hidden_dim + 1, output_dim, bias=False)
        nn.init.zeros_(self.last.weight)

    def _features(self, condition: Tensor) -> Tensor:
        h = self.hidden(condition)
        radial = (condition.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        return torch.cat((F.gelu(h) + 0.5 * h, radial), dim=-1)

    def forward(self, condition: Tensor) -> Tensor:
        value = self.last(self._features(condition))
        zero_value = self.last(self._features(torch.zeros_like(condition)))
        result = value - zero_value
        nonzero = condition.ne(0).any(dim=-1, keepdim=True)
        return torch.where(nonzero, result, torch.zeros_like(result))


class ZeroInitializedFiLM(nn.Module):
    def __init__(self, width: int, hidden_dim: int = 128):
        super().__init__()
        self.width = width
        self.parameters_from_condition = ExactZeroConditionMap(2 * width, hidden_dim)

    def modulation(self, condition: Tensor) -> Tuple[Tensor, Tensor]:
        _matrix("condition", condition, (condition.shape[0], 256))
        raw_gamma, raw_beta = self.parameters_from_condition(condition).split(self.width, dim=-1)
        return 3.0 * torch.tanh(raw_gamma / 3.0), 3.0 * torch.tanh(raw_beta / 3.0)

    def forward(self, hidden: Tensor, condition: Tensor, *, enabled: bool = True,
                collect_stats: bool = True
                ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor, Tensor, int]]]:
        if hidden.ndim != 3 or hidden.shape[0] != condition.shape[0] or hidden.shape[-1] != self.width:
            raise ValueError("FiLM hidden shape must be [samples, sites, width]")
        if enabled:
            gamma, beta = self.modulation(condition)
        else:
            gamma = hidden.new_zeros((hidden.shape[0], self.width))
            beta = torch.zeros_like(gamma)
        effective = gamma[:, None, :] * hidden + beta[:, None, :]
        result = hidden + effective
        if not collect_stats:
            return result, None
        # Raw squared sums give correctly site-weighted diagnostics across chunks.
        sites = hidden.shape[1]
        return result, (gamma.square().sum() * sites, beta.square().sum() * sites,
                        effective.square().sum(), hidden.numel())


class ParentSelfAttention(nn.Module):
    """Exact attention inside one parent; query chunks avoid a full n-by-n score.

    The caller supplies one parent at a time.  Each query chunk attends every
    key in that parent, so chunking does not truncate its biological context.
    """
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must be divisible by its head count")
        self.width, self.heads, self.head_dim = width, heads, width // heads
        self.pre_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.post_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))
        self.distance_strength = nn.Parameter(torch.zeros(()))

    def forward(self, hidden: Tensor, *, distances: Optional[Tensor], query_chunk_size: int) -> Tensor:
        if query_chunk_size < 1:
            raise ValueError("Attention query chunk size must be positive")
        batch, sites, width = hidden.shape
        packed = self.qkv(self.pre_norm(hidden)).view(batch, sites, 3, self.heads, self.head_dim)
        query, key, value = (x.transpose(1, 2) for x in packed.unbind(dim=2))
        parts = []
        for start in range(0, sites, query_chunk_size):
            stop = min(start + query_chunk_size, sites)
            scores = torch.matmul(query[:, :, start:stop], key.transpose(-1, -2)) / sqrt(self.head_dim)
            if distances is not None:
                distance = distances[start:stop].to(device=hidden.device, dtype=hidden.dtype)
                affinity = torch.where(torch.isfinite(distance),
                                       (1.0 - distance / 12.0).clamp(min=0.0),
                                       torch.zeros_like(distance))
                scores = scores + F.softplus(self.distance_strength) * affinity[None, None]
            parts.append(torch.matmul(scores.softmax(dim=-1), value))
        attended = torch.cat(parts, dim=2).transpose(1, 2).reshape(batch, sites, width)
        combined = hidden + self.output(attended)
        return combined + self.ffn(self.post_norm(combined))


SHALLOW_BRANCH_SCALES = {
    "site_context": 0.12,
    "masked_llr": 0.30,
    "kinase404": 1.00,
    "af27": 0.30,
    "esm2": 0.08,
}


class ContentSiteTower(nn.Module):
    def __init__(self, hidden_dim: int, attention_heads: int):
        super().__init__()
        self.shallow = nn.ModuleDict({name: nn.Sequential(nn.LayerNorm(width),
                                  nn.Linear(width, hidden_dim), nn.GELU())
                                  for name, width in SITE_WIDTHS.items()})
        # Depth-1 cross-parent scaffold context: full protein length, not the
        # observed site subset or a learned ID embedding.
        self.parent_context = nn.Sequential(nn.LayerNorm(2560),
                                            nn.Linear(2560, hidden_dim), nn.GELU())
        self.parent_gate = nn.Linear(hidden_dim, hidden_dim)
        self.motif_linear = nn.Linear(404, hidden_dim)
        self.scaffold_linear = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 16))
        self.scaffold_cross = nn.Linear(2 * hidden_dim, hidden_dim)
        self.shallow_norm = nn.LayerNorm(hidden_dim)
        self.parent_attention = ParentSelfAttention(hidden_dim, attention_heads)
        self.program_projection = nn.Linear(hidden_dim, 64)
        self.film1 = ZeroInitializedFiLM(hidden_dim, hidden_dim)
        self.film2 = ZeroInitializedFiLM(hidden_dim, hidden_dim)
        self.film3 = ZeroInitializedFiLM(64, hidden_dim)
        self.log_tau_div = nn.Parameter(torch.zeros(()))

    @property
    def tau_div(self) -> Tensor:
        return self.log_tau_div.exp()

    @staticmethod
    def split_static(loadings: Tensor) -> Tuple[Tensor, Tensor]:
        common = loadings.mean(dim=0, keepdim=True).expand_as(loadings)
        intra = torch.zeros_like(loadings) if loadings.shape[0] == 1 else loadings - common
        return common, intra

    def shallow_features(self, features: SiteFeatures, indices: Tensor) -> Tensor:
        projected = [SHALLOW_BRANCH_SCALES[name] * self.shallow[name](
                     getattr(features, name).index_select(0, indices))
                     for name in SITE_WIDTHS]
        local = torch.stack(projected).sum(dim=0)
        if features.parent_pool_mean is not None:
            parent_indices = features.parent_ids.index_select(0, indices)
            mean = features.parent_pool_mean.index_select(0, parent_indices)
            std = features.parent_pool_std.index_select(0, parent_indices)
            ctx = 0.20 * self.parent_context(torch.cat((mean, std), dim=-1))
            k_raw = features.kinase404.index_select(0, indices)
            k_centered = (k_raw - k_raw.mean(dim=-1, keepdim=True)) / 33.3
            m_lin = self.motif_linear(k_centered)
            scaffold_proj = torch.tanh(self.scaffold_linear(mean) * 3.5)
            out_dim = self.motif_linear.out_features
            repeats = (out_dim + scaffold_proj.shape[-1] - 1) // scaffold_proj.shape[-1]
            p_lin = scaffold_proj.repeat(1, repeats)[:, :out_dim]
            cross = 0.35 * self.scaffold_cross(torch.cat((m_lin, m_lin * p_lin), dim=-1))
            gate = 0.30 * torch.tanh(self.parent_gate(ctx))
            return self.shallow_norm(local * (1.0 + gate) + ctx) + cross
        return self.shallow_norm(local)

    def parent_loadings(self, shallow: Tensor, condition: Tensor, *, distances: Optional[Tensor],
                        query_chunk_size: int, film_layers: Tuple[bool, bool, bool]
                        ) -> Tuple[Tensor, Tuple[tuple, tuple, tuple]]:
        hidden = shallow.unsqueeze(0).expand(condition.shape[0], -1, -1)
        hidden, first = self.film1(hidden, condition, enabled=film_layers[0])
        hidden = self.parent_attention(hidden, distances=distances, query_chunk_size=query_chunk_size)
        hidden, second = self.film2(hidden, condition, enabled=film_layers[1])
        loadings, third = self.film3(self.program_projection(hidden) / 2.5, condition, enabled=film_layers[2])
        return loadings, (first, second, third)


_ORTH_BASIS_CACHE: Dict[tuple, Tuple[weakref.ReferenceType[Tensor], Tensor]] = {}


def _compute_orth_basis(l_basis: Tensor, raw_dtype: torch.dtype) -> Tensor:
    """Compute the reduced-QR orthonormal basis of [l_basis, 1] without tracking gradients."""
    qr_dt = torch.float64 if raw_dtype == torch.float64 else torch.float32
    with torch.no_grad():
        n_sites = l_basis.shape[0]
        lf = l_basis.detach().to(qr_dt)
        l_aug = torch.cat((lf, torch.ones((n_sites, 1), device=lf.device, dtype=qr_dt)), dim=1)
        q_l, _ = torch.linalg.qr(l_aug, mode="reduced")
        return q_l.to(raw_dtype)


def _cached_orth_basis(l_basis: Tensor, raw_dtype: torch.dtype) -> Tensor:
    """Return the reduced-QR basis of [l_basis, 1], bypassing cache when grad-tracked."""
    if l_basis.requires_grad:
        return _compute_orth_basis(l_basis, raw_dtype)
    qr_dt = torch.float64 if raw_dtype == torch.float64 else torch.float32
    key = (
        id(l_basis),
        int(l_basis._version),
        tuple(l_basis.shape),
        str(l_basis.device),
        str(l_basis.dtype),
        str(qr_dt),
        str(raw_dtype),
    )
    hit = _ORTH_BASIS_CACHE.get(key)
    if hit is not None and hit[0]() is l_basis:
        return hit[1]
    q_cast = _compute_orth_basis(l_basis, raw_dtype)
    for stale_key in [k for k, (ref, _) in _ORTH_BASIS_CACHE.items() if ref() is None]:
        _ORTH_BASIS_CACHE.pop(stale_key, None)
    if len(_ORTH_BASIS_CACHE) >= 8:
        _ORTH_BASIS_CACHE.clear()
    _ORTH_BASIS_CACHE[key] = (weakref.ref(l_basis), q_cast)
    return q_cast


def bounded_residual(program: Tensor, raw: Tensor, fraction: float = 0.15, *,
                     mode: str = "sign_gated", l_basis: Optional[Tensor] = None,
                     u_basis: Optional[Tensor] = None) -> Tensor:
    """A structural bound on the residual, with no clipping of the program.

    Supports 'sign_gated' (default pointwise R=rho*A*tanh(raw)) and 'orth_rms'
    (site-axis orthogonal-subspace projection: QR-project each sample row
    independently onto the orthogonal complement of [Lstatic, 1] along the site
    axis S, then bound row-wise RMS to rho * ||A_i||_RMS, ensuring exact
    B=96 == B=1 consistency).
    """
    if not 0.0 <= fraction <= 0.15 or program.shape != raw.shape:
        raise ValueError("Residual fraction must be in [0,.15] and shapes must agree")
    if mode not in ("sign_gated", "orth_rms"):
        raise ValueError(f"Unsupported residual mode: {mode!r}")
    if fraction == 0.0:
        return torch.zeros_like(raw)
    rho = fraction / (1.0 + fraction)
    if mode == "sign_gated":
        return rho * program * torch.tanh(raw)
    n_sites = raw.shape[-1]
    if l_basis is not None and l_basis.ndim == 2 and l_basis.shape[0] == n_sites and n_sites >= 2:
        q_cast = _cached_orth_basis(l_basis, raw.dtype)
        r_orth = raw - (raw @ q_cast) @ q_cast.T
    elif n_sites >= 2:
        r_orth = raw - raw.mean(dim=-1, keepdim=True)
    else:
        r_orth = raw
    a_rms = program.detach().square().mean(dim=-1, keepdim=True).sqrt()
    r_rms = (r_orth.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
    cap = rho * a_rms
    scale = cap * torch.tanh(r_rms / cap.clamp_min(1e-12)) / r_rms
    return torch.where(a_rms > 1e-12, r_orth * scale, torch.zeros_like(raw))

def _rms(value: Tensor, dim=None) -> Tensor:
    return value.square().mean(dim=dim).sqrt()


def _cosine(left: Tensor, right: Tensor) -> Tensor:
    numerator = (left * right).sum()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30),
                       numerator.new_full((), float("nan")))


def dynamic_budget(program: Tensor, residual: Tensor, dynamic: Tensor,
                   steady: Tensor, condition: Tensor) -> Dict[str, Tensor]:
    # These are audit observations, not a differentiable budget penalty.  The
    # residual is bounded structurally; differentiating RMS(0) would otherwise
    # introduce a 0 * infinity gradient at an exactly disabled component.
    program, residual, dynamic, steady, condition = (
        value.detach() for value in (program, residual, dynamic, steady, condition))
    p, r, d = _rms(program), _rms(residual), _rms(dynamic)
    active = d > 0
    nan = d.new_full((), float("nan"))
    per_d = _rms(dynamic, dim=1)
    return {
        "program_rms": p, "residual_rms": r, "D_rms": d,
        "Dsteady_rms": _rms(steady), "Dcondition_rms": _rms(condition),
        "program_fraction": torch.where(active, p / d.clamp_min(1e-30), nan),
        "residual_fraction": torch.where(active, r / d.clamp_min(1e-30), nan),
        "dynamic_nonzero": active,
        "program_residual_cosine": _cosine(program, residual),
        "program_residual_correlation": _cosine(program - program.mean(), residual - residual.mean()),
        "steady_condition_cosine": _cosine(steady, condition),
        "per_sample_program_fraction": torch.where(per_d > 0, _rms(program, dim=1) / per_d.clamp_min(1e-30), nan),
        "per_sample_residual_fraction": torch.where(per_d > 0, _rms(residual, dim=1) / per_d.clamp_min(1e-30), nan),
    }


class HumanSharedProgram(nn.Module):
    """Steady-state reference prototype (superseded in v2 production by `BatchedSharedProgram`).

    Retained for skeleton contract checks, engineering unit tests, and historical
    provenance audits. For v2 production training and frozen-ensemble inference, use
    `shared_program.curriculum.BatchedSharedProgram` (aliased as
    `scp2000.architecture.SharedProgramDecoder`).

    RNA forward plus an explicitly training-only, condition-bridge decoder.

    F0: [B,S]; delta_protein: [B,P], indexed by SiteFeatures.parent_ids.
    The parent index is the shared human protein axis, not a site-specific dP.
    No tier flag or measured-loading argument exists: every site uses content.
    """
    def __init__(self, rna_dim: int, hidden_dim: int = 128, attention_heads: int = 4,
                 program_dim: int = 64, condition_dim: int = 256,
                 residual_fraction: float = 0.15, *, corum_dim: Optional[int] = None,
                 catalogue_parent_ids: Optional[Tensor] = None, engineering_fixture: bool = False):
        super().__init__()
        if program_dim != 64 or condition_dim != 256:
            raise ValueError("The human contract fixes K=64 and condition_dim=256")
        if hidden_dim < 4 or attention_heads < 1 or not 0 <= residual_fraction <= 0.15:
            raise ValueError("Invalid model width, head count or residual budget")
        if catalogue_parent_ids is None and engineering_fixture is not True:
            raise ValueError("The production model requires the full authenticated human parent catalogue")
        self.rna_dim, self.hidden_dim = rna_dim, hidden_dim
        self.residual_fraction = residual_fraction
        self.residual_rho = residual_fraction / (1.0 + residual_fraction)
        self.condition_encoder = ExpressionConditionEncoder(rna_dim, corum_dim=corum_dim)
        catalogue = counts = None
        if catalogue_parent_ids is not None:
            _ids("catalogue parent IDs", catalogue_parent_ids, HUMAN_SITE_COUNT)
            catalogue = catalogue_parent_ids.detach().clone()
            if bool((catalogue < 0).any()) or int(catalogue.max()) >= HUMAN_PARENT_COUNT:
                raise ValueError("Catalogue parents must match the canonical human axis")
            counts = torch.bincount(catalogue, minlength=HUMAN_PARENT_COUNT)
            if bool((counts == 0).any()):
                raise ValueError("The human catalogue parent population is incomplete")
        self.register_buffer("catalogue_parent_ids", catalogue, persistent=False)
        self.register_buffer("catalogue_parent_counts", counts, persistent=False)
        self.steady_program = nn.Linear(256, 64)
        self.condition_program = ExactZeroConditionMap(64, hidden_dim)
        self.site_tower = ContentSiteTower(hidden_dim, attention_heads)
        self.alpha_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)
        self.residual_sample = nn.Linear(256, hidden_dim)
        self.residual_site = nn.Linear(hidden_dim, hidden_dim)

    def validate_complete_parents(self, sites: SiteFeatures) -> None:
        if self.catalogue_parent_ids is None:
            if sites.catalogue_indices is not None:
                raise ValueError("A catalogue site subset requires a full parent population witness")
            return
        indices = sites.catalogue_indices
        if indices is None:
            raise ValueError("A complete parent context requires canonical site indices")
        _ids("catalogue site indices", indices, len(sites.parent_ids))
        if (indices.device != self.catalogue_parent_ids.device or bool((indices < 0).any())
                or int(indices.max()) >= HUMAN_SITE_COUNT or indices.unique().numel() != indices.numel()
                or not torch.equal(self.catalogue_parent_ids.index_select(0, indices), sites.parent_ids)):
            raise ValueError("Site indices do not match the complete human parent catalogue")
        counts = torch.bincount(sites.parent_ids, minlength=HUMAN_PARENT_COUNT)
        if bool(((counts > 0) & (counts != self.catalogue_parent_counts)).any()):
            raise ValueError("Every selected mother protein must include all of its canonical sites")

    def dynamic_only_named_parameters(self):
        """F loss may update alpha/shared shallow, never these D-only weights."""
        shared_prefixes = (
            "alpha_head.",
            "site_tower.shallow.",
            "site_tower.shallow_norm.",
            "site_tower.parent_context.",
            "site_tower.parent_gate.",
            "site_tower.motif_linear.",
            "site_tower.scaffold_linear.",
            "site_tower.scaffold_cross.",
        )
        for name, parameter in self.named_parameters():
            if name.startswith(shared_prefixes):
                continue
            yield name, parameter

    def forward(self, rna: Tensor, sites: SiteFeatures, F0: Tensor, delta_protein: Tensor,
                *, mode: str, sample_groups: Optional[Tensor] = None,
                anchor_reference: Optional[AnchorReference] = None,
                condition_priors: Optional[ConditionPriors] = None,
                geometry: Optional[Mapping[int, ParentGeometry]] = None,
                sample_chunk_size: int = 4, attention_query_chunk_size: int = 128,
                interventions: Optional[Interventions] = None,
                return_loadings: bool = False) -> ProgramOutput:
        embedding, condition, valid = self.condition_encoder.anchored(
            rna, mode=mode, sample_groups=sample_groups, reference=anchor_reference,
            condition_priors=condition_priors)
        acute = anchor_reference is not None and anchor_reference.resolved_route == "control"
        if acute:
            requested = interventions or Interventions()
            interventions = Interventions(requested.film_layers, requested.zero_condition,
                                          requested.zero_static_loadings, disable_residual=True)
            F0, delta_protein = torch.zeros_like(F0), torch.zeros_like(delta_protein)
        return self._decode(embedding, condition, valid, sites, F0, delta_protein,
                            geometry=geometry, sample_chunk_size=sample_chunk_size,
                            query_chunk_size=attention_query_chunk_size,
                            interventions=interventions, return_loadings=return_loadings,
                            steady_enabled=not acute)

    def forward_from_state(self, state_embedding: Tensor, delta_condition: Tensor,
                           sites: SiteFeatures, F0: Tensor, delta_protein: Tensor, *,
                           mode: str, source: str,
                           geometry: Optional[Mapping[int, ParentGeometry]] = None,
                           sample_chunk_size: int = 4, attention_query_chunk_size: int = 128,
                           interventions: Optional[Interventions] = None,
                           return_loadings: bool = False) -> ProgramOutput:
        """Bridge training reads conditional responses, not fabricated steady RNA.

        The bridge emits delta_condition; state_embedding must be zeros.  The
        paired/state-difference loss is supplied by the training harness.  This
        route is rejected in eval(), while the deployment model has no bridge
        module, PTM input, or latent-override argument on its RNA forward.
        """
        _mode(mode)
        if not self.training or source != "ptm_train":
            raise ValueError("External state codes are restricted to explicit PTM training")
        _matrix("state_embedding", state_embedding, (delta_condition.shape[0], 256))
        if bool(state_embedding.ne(0).any()):
            raise ValueError("No-RNA bridge training does not supply a steady RNA embedding")
        valid = torch.ones(delta_condition.shape[0], dtype=torch.bool, device=delta_condition.device)
        return self._decode(state_embedding, delta_condition, valid, sites, F0, delta_protein,
                            geometry=geometry, sample_chunk_size=sample_chunk_size,
                            query_chunk_size=attention_query_chunk_size,
                            interventions=interventions, return_loadings=return_loadings,
                            steady_enabled=False)

    def _decode(self, embedding: Tensor, condition: Tensor, anchor_valid: Tensor,
                sites: SiteFeatures, F0: Tensor, delta_protein: Tensor, *,
                geometry: Optional[Mapping[int, ParentGeometry]], sample_chunk_size: int,
                query_chunk_size: int, interventions: Optional[Interventions],
                return_loadings: bool, steady_enabled: bool) -> ProgramOutput:
        count = sites.validate()
        self.validate_complete_parents(sites)
        batch = embedding.shape[0]
        _matrix("condition", condition, (batch, 256))
        _matrix("F0", F0, (batch, count))
        if delta_protein.ndim != 2 or delta_protein.shape[0] != batch:
            raise ValueError("delta_protein must have shape [samples, proteins]")
        _matrix("delta_protein", delta_protein, tuple(delta_protein.shape))
        if int(sites.parent_ids.max()) >= delta_protein.shape[1]:
            raise ValueError("A site parent is missing from the protein input axis")
        if batch < 1 or sample_chunk_size < 1 or query_chunk_size < 1:
            raise ValueError("Sample and attention chunks must be positive")
        for value in (sites.site_context, F0, delta_protein, condition):
            if value.device != embedding.device or value.dtype != embedding.dtype:
                raise ValueError("All decoder inputs must share the embedding device and dtype")
        ablation = interventions or Interventions()
        ablation.validate()
        if ablation.zero_condition:
            condition = torch.zeros_like(condition)
        u = self.steady_program(embedding) if steady_enabled else embedding.new_zeros((batch, 64))
        du = self.condition_program(condition)
        sample_residual = self.residual_sample(embedding + condition)
        indices_all, static_all, alpha_all, delta_all, parent_all, intra_all = [], [], [], [], [], []
        collected = {name: [] for name in ("Dsteady", "Dsteady_parent", "Dsteady_intra",
                                          "Dcondition", "residual_raw", "residual")}
        film_sums = [[] for _ in range(3)]
        for parent, indices in group_sites_by_parent(sites.parent_ids):
            parent_geometry = (geometry or {}).get(parent)
            distances = None
            if parent_geometry is not None:
                parent_geometry.validate(indices)
                distances = parent_geometry.distances.detach()
            shallow = self.site_tower.shallow_features(sites, indices)
            base, _ = self.site_tower.parent_loadings(
                shallow, embedding.new_zeros((1, 256)), distances=distances,
                query_chunk_size=query_chunk_size, film_layers=(True, True, True))
            original_static = base[0]
            common, intra = self.site_tower.split_static(original_static)
            if ablation.zero_static_loadings:
                common, intra = torch.zeros_like(common), torch.zeros_like(intra)
            scaled_intra = self.site_tower.tau_div * intra
            static = common + scaled_intra
            alpha = self.alpha_head(shallow).squeeze(-1)
            site_residual = self.residual_site(shallow)
            group_parts = {name: [] for name in collected}
            group_delta = []
            for start in range(0, batch, sample_chunk_size):
                stop = min(start + sample_chunk_size, batch)
                local_condition = condition[start:stop]
                conditional, film_stats = self.site_tower.parent_loadings(
                    shallow, local_condition, distances=distances,
                    query_chunk_size=query_chunk_size, film_layers=ablation.film_layers)
                delta = conditional - original_static.unsqueeze(0)
                active = local_condition.ne(0).any(dim=-1)[:, None, None]
                if not any(ablation.film_layers):
                    delta = torch.zeros_like(delta)
                else:
                    delta = torch.where(active, delta, torch.zeros_like(delta))
                steady = torch.matmul(u[start:stop], static.T)
                steady_parent = torch.matmul(u[start:stop], common.T)
                steady_intra = torch.matmul(u[start:stop], scaled_intra.T)
                conditional_dynamic = (du[start:stop, None, :] * (static[None] + delta)).sum(dim=-1)
                program = steady + conditional_dynamic
                raw = torch.matmul(sample_residual[start:stop], site_residual.T) / sqrt(self.hidden_dim)
                residual = (torch.zeros_like(raw) if ablation.disable_residual else
                            bounded_residual(program, raw, self.residual_fraction))
                for key, value in (("Dsteady", steady), ("Dsteady_parent", steady_parent),
                                   ("Dsteady_intra", steady_intra), ("Dcondition", conditional_dynamic),
                                   ("residual_raw", raw), ("residual", residual)):
                    group_parts[key].append(value)
                if return_loadings:
                    group_delta.append(delta)
                for layer, stats in enumerate(film_stats):
                    film_sums[layer].append(stats)
            for key in collected:
                collected[key].append(torch.cat(group_parts[key], dim=0))
            indices_all.append(indices)
            static_all.append(static)
            parent_all.append(common)
            intra_all.append(intra)
            alpha_all.append(alpha)
            if return_loadings:
                delta_all.append(torch.cat(group_delta, dim=0))
        inverse = torch.argsort(torch.cat(indices_all))
        values = {key: torch.cat(parts, dim=1).index_select(1, inverse)
                  for key, parts in collected.items()}
        alpha = torch.cat(alpha_all).index_select(0, inverse)
        delta_f = delta_protein.index_select(1, sites.parent_ids) * alpha[None]
        f_new = F0 + delta_f
        program = values["Dsteady"] + values["Dcondition"]
        dynamic = program + values["residual"]
        film = {}
        for layer, records in enumerate(film_sums, start=1):
            denominator = sum(record[3] for record in records)
            for position, name in enumerate(("gamma_rms", "beta_rms", "effective_rms")):
                film[f"film{layer}_{name}"] = (sum(record[position].detach() for record in records) / denominator).sqrt()
        return ProgramOutput(
            F0=F0, deltaF=delta_f, Fnew=f_new, Dsteady=values["Dsteady"],
            Dcondition=values["Dcondition"], program=program,
            residual_raw=values["residual_raw"], residual=values["residual"], D=dynamic,
            yhat=f_new + dynamic, Usteady=u, deltaU=du, delta_condition=condition,
            anchor_valid=anchor_valid, alpha_s=alpha,
            budget=dynamic_budget(program, values["residual"], dynamic,
                                  values["Dsteady"], values["Dcondition"]),
            film_modulation=film,
            Dsteady_parent=values["Dsteady_parent"], Dsteady_intra=values["Dsteady_intra"],
            tau_div=self.site_tower.tau_div,
            Lstatic=(torch.cat(static_all).index_select(0, inverse) if return_loadings else None),
            deltaL=(torch.cat(delta_all, dim=1).index_select(1, inverse) if return_loadings else None),
            Lparent=(torch.cat(parent_all).index_select(0, inverse) if return_loadings else None),
            Lintra=(torch.cat(intra_all).index_select(0, inverse) if return_loadings else None))


class PTMStateBridge(nn.Module):
    """Training-only Prot + context-half PTM encoder; query-half is never input.

    eligible_mask is the reader-certified complete observed support fixed
    before random masking.  Context/query must partition that exact support;
    their union cannot silently redefine eligibility to a convenient subset.
    """
    def __init__(self, protein_dim: int, ptm_dim: int, hidden_dim: int = 256,
                 condition_dim: int = 256, *, parent_ids: Tensor, use_log_scale: bool = False):
        super().__init__()
        if protein_dim < 1 or ptm_dim < 2 or condition_dim != 256:
            raise ValueError("The bridge needs protein, masked PTM, and 256 condition channels")
        self.protein_dim, self.ptm_dim = protein_dim, ptm_dim
        _ids("bridge PTM parent IDs", parent_ids, ptm_dim)
        if bool((parent_ids < 0).any()) or torch.unique(parent_ids).numel() < 2:
            raise ValueError("Bridge PTM axis needs at least two authenticated parents")
        self.parent_count = int(parent_ids.max()) + 1
        pid = parent_ids.detach().clone()
        order = torch.argsort(pid, stable=True)
        counts = torch.bincount(pid, minlength=self.parent_count)
        ends = counts.cumsum(dim=0)
        starts = ends - counts
        self.register_buffer("parent_ids", pid, persistent=False)
        self.register_buffer("sort_order", order, persistent=False)
        self.register_buffer("parent_starts", starts, persistent=False)
        self.register_buffer("parent_ends", ends, persistent=False)
        self.network = nn.Sequential(nn.Linear(protein_dim + 2 * self.parent_count, 48),
                                     nn.GELU(), nn.Linear(48, condition_dim))
        self.log_scale = nn.Parameter(torch.zeros(())) if use_log_scale else None

    def forward(self, protein: Tensor, ptm: Tensor, context_mask: Tensor,
                prediction_mask: Tensor, *, eligible_mask: Tensor) -> Tensor:
        if not self.training:
            raise ValueError("The PTM bridge is unavailable for inference")
        batch = protein.shape[0]
        _matrix("bridge protein", protein, (batch, self.protein_dim))
        if tuple(ptm.shape) != (batch, self.ptm_dim) or not ptm.is_floating_point():
            raise ValueError("PTM must have shape [samples, bridge_ptm_features]")
        for name, mask in (("context_mask", context_mask), ("prediction_mask", prediction_mask),
                           ("eligible_mask", eligible_mask)):
            if mask.shape != ptm.shape or mask.dtype != torch.bool or mask.device != ptm.device:
                raise ValueError(f"{name} must be an explicit boolean mask on the PTM device")
        if protein.device != ptm.device or protein.dtype != ptm.dtype:
            raise ValueError("Bridge modalities must share device and dtype")
        overlap = int((context_mask & prediction_mask).sum())
        soft_check("model.bridge.context_query_disjoint", overlap == 0, value=overlap,
                   detail="sites in both bridge context and prediction")
        uncovered = int((context_mask | prediction_mask).ne(eligible_mask).sum())
        soft_check("model.bridge.masks_partition_eligible", uncovered == 0, value=uncovered,
                   detail="sites where context|query differs from eligible support")
        if self.parent_ids.device != ptm.device:
            raise ValueError("Bridge PTM and its parent catalogue must share the same device")
        parents = self.parent_ids[None].expand(batch, -1)
        context_parents, query_parents = (
            torch.zeros(batch, self.parent_count, dtype=torch.long, device=ptm.device)
            .scatter_add_(1, parents, mask.long()).ne(0) for mask in (context_mask, prediction_mask))
        shared = int((context_parents & query_parents).sum())
        soft_check("model.bridge.parent_leak_context_query", shared == 0, value=shared,
                   detail="mother proteins with sibling sites in both bridge context and query")
        context_count, query_count = context_parents.sum(1), query_parents.sum(1)
        imbalance = int((context_count - query_count).abs().max()) if batch else 0
        soft_check("model.bridge.half_parents_held_out",
                   not bool((context_count == 0).any()) and imbalance == 0, value=imbalance,
                   detail="max |context parents - query parents| per sample (or a sample with no context)")
        nonfinite = int((~torch.isfinite(ptm[context_mask])).sum())
        soft_check("model.bridge.visible_ptm_finite", nonfinite == 0, value=nonfinite,
                   detail="non-finite visible bridge PTM values")
        visible = torch.where(context_mask, ptm, torch.zeros_like(ptm))
        vis_sorted = visible.index_select(1, self.sort_order).double()
        cnt_sorted = context_mask.index_select(1, self.sort_order).double()
        vis_cs = F.pad(vis_sorted.cumsum(dim=1), (1, 0))
        cnt_cs = F.pad(cnt_sorted.cumsum(dim=1), (1, 0))
        parent_sum = (vis_cs.index_select(1, self.parent_ends) - vis_cs.index_select(1, self.parent_starts)).to(ptm.dtype)
        parent_cnt = (cnt_cs.index_select(1, self.parent_ends) - cnt_cs.index_select(1, self.parent_starts)).to(ptm.dtype)
        parent_mean = parent_sum / parent_cnt.clamp_min(1.0)
        prot_scale = protein.detach().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        vis_parents = context_parents.sum(dim=-1, keepdim=True).to(ptm.dtype).clamp_min(1.0).sqrt()
        prot_norm = protein / prot_scale * 4.0
        vis_norm = parent_mean / vis_parents * 4.0
        mask_feat = context_parents.to(ptm.dtype) / vis_parents * 0.05
        out = self.network(torch.cat((prot_norm, vis_norm, mask_feat), dim=1))
        return out * self.log_scale.exp() if self.log_scale is not None else out
