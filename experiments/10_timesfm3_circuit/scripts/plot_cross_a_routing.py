"""Plot cross-A channel transfer independently of model inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.io import read_json
from retrieval.plotting import (
    ACCENT,
    INK,
    MODEL_COLORS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

CHANNELS = ("qk", "ov", "qk_ov", "current_residual")
LABELS = ("QK", "OV", "QK + OV", "current\nresidual")
CONDITIONS = ("bare", "anti_prefix", "random_injected", "anti_injected")
CONDITION_LABELS = ("bare", "actual anti", "random vector", "anti vector")
COLORS = (INK, ACCENT, MUTED, MODEL_COLORS["timestral"])
MARKERS = ("o", "s", "o", "s")


def errorbar(ax, x, record, color, marker="o", label=None):
    median = record["median"]
    ax.errorbar(
        x,
        median,
        yerr=[[median - record["q25"]], [record["q75"] - median]],
        color=color,
        marker=marker,
        capsize=2,
        markersize=4,
        label=label,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/cross_a_routing.json")
    )
    parser.add_argument("--output", type=Path, default=Path("figs/cross_a_routing.png"))
    args = parser.parse_args(argv)
    data = read_json(args.input)
    summary = data["summary"]
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.7))
    x = np.arange(len(CHANNELS))
    for index, condition in enumerate(CONDITIONS):
        for channel_index, channel in enumerate(CHANNELS):
            errorbar(
                axes[0],
                channel_index + 0.16 * (index - 1.5),
                summary["conditions"][condition]["cross"][channel]["donor_projection"],
                COLORS[index],
                marker=MARKERS[index],
                label=CONDITION_LABELS[index] if channel_index == 0 else None,
            )
    axes[0].axhline(0, color=INK, linewidth=0.7)
    axes[0].axhline(1, color=INK, linewidth=0.7, linestyle=":")
    axes[0].set(
        title="A  Receiver A + donor B channel",
        ylabel="Projection toward donor B",
        xticks=x,
        xticklabels=LABELS,
    )
    axes[0].legend(fontsize=6)
    for index, condition in enumerate(("random_injected", "anti_injected")):
        color = COLORS[index + 2]
        axes[1].axhline(
            summary["conditions"][condition]["receiver"]["nmse_a"]["median"],
            color=color,
            linestyle=":",
            label=f"{CONDITION_LABELS[index + 2]} intact",
        )
        for channel_index, channel in enumerate(CHANNELS):
            errorbar(
                axes[1],
                channel_index + 0.16 * (index - 0.5),
                summary["clamps"][condition][channel]["nmse_a"],
                color,
                marker=MARKERS[index + 2],
            )
    axes[1].axhline(
        summary["conditions"]["bare"]["receiver"]["nmse_a"]["median"],
        color=INK,
        linestyle="--",
        label="bare",
    )
    axes[1].set(
        title="B  Clamp rescued channel back to bare A",
        ylabel="Next-A NMSE",
        yscale="log",
        xticks=x,
        xticklabels=LABELS,
    )
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
