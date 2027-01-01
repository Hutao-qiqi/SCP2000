"""Registry mapping declarative chart type names to active plotting implementations.

Maintains ACTIVE_IMPL and TYPES dictionaries linking layout specification keys
such as forest, heatmap_tile, line_ci, roc, volcano, and waterfall to renderer
functions loaded lazily via get. Centralizes dispatch across figure composition
scripts to preserve consistent chart behavior and reproducible rendering pipelines.
"""
from __future__ import annotations

import importlib
from typing import Callable, Dict, Tuple

_IMPL: Dict[str, Tuple[str, str]] = {
    "alluvial": ("complex_masters", "plot_alluvial"),
    "bar_grouped": ("bar_master", "plot"),
    "box_summary": ("complex_masters", "plot_box_summary"),
    "bubble_matrix": ("complex_masters", "plot_bubble_matrix"),
    "contour_trajectory": ("complex_masters", "plot_contour_trajectory"),
    "embedding": ("chart_masters", "plot_embedding"),
    "forest": ("chart_masters", "plot_forest"),
    "heatmap_annotated": ("complex_masters", "plot_heatmap_annotated"),
    "heatmap_tile": ("chart_masters", "plot_heatmap_tile"),
    "km": ("chart_masters", "plot_km"),
    "line_ci": ("complex_masters", "plot_line_ci"),
    "lollipop": ("chart_masters", "plot_lollipop"),
    "quadrant_scatter": ("complex_masters", "plot_quadrant_scatter"),
    "ridgeline": ("chart_masters", "plot_ridgeline"),
    "roc": ("complex_masters", "plot_roc"),
    "scatter_regression": ("chart_masters", "plot_scatter_regression"),
    "stacked_bar": ("chart_masters", "plot_stacked_bar"),
    "strip_jitter": ("ref_bank_fix_a", "plot_strip_brackets_sem"),
    "timecourse": ("ref_bank_ext", "plot_timecourse_panel"),
    "violin_box": ("ref_bank_charts", "plot_faceted_genotype_violin"),
    "volcano": ("complex_masters", "plot_volcano"),
    "waterfall": ("chart_masters", "plot_waterfall"),
}

ACTIVE_IMPL = _IMPL
TYPES = sorted(_IMPL)


def get(chart_type: str) -> Callable:
    """Return the master drawing function for chart_type."""
    if chart_type not in _IMPL:
        raise KeyError(f"Unknown chart type {chart_type!r}. Supported: {TYPES}")
    mod_name, fn_name = _IMPL[chart_type]
    if __package__:
        mod = importlib.import_module(f".{mod_name}", package=__package__)
    else:
        mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


__all__ = ["ACTIVE_IMPL", "TYPES", "get"]
