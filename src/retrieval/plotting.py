"""Shared publication plotting style (3.25-inch column / 7-inch text width)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt

COLUMN_WIDTH = 3.25
TEXT_WIDTH = 7.0
INK = "#262626"
MUTED = "#737373"
GRID = "#E8E8E8"
ACCENT = "#D55E00"
MODEL_COLORS = {
    "timestral": "#009E73",
    "ciproto": "#0072B2",
    "timesfm3": "#D55E00",
    "chronos2": "#CC79A7",
}
MODEL_LINESTYLES = {
    "timestral": "-",
    "ciproto": (0, (4, 2)),
    "timesfm3": "-.",
    "chronos2": ":",
}
MODEL_LABELS = {
    "timestral": "Timestral-209M",
    "ciproto": "ci-proto (Mamba-3)",
    "timesfm3": "TimesFM 3.0",
    "chronos2": "Chronos-2 (P=16)",
}
STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
}


def apply_style() -> None:
    """Apply the shared style without third-party plotting dependencies."""
    cast(Any, plt.rcParams).update(STYLE)


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a figure and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
