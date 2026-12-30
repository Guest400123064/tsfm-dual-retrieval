"""Plot same-A QK/OV mediation independently of model inference."""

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

ARMS = ("actual_anti", "random_injected", "anti_injected")
LABELS = ("actual anti", "random vector", "anti vector")
COLORS = (ACCENT, MUTED, MODEL_COLORS["timestral"])
CHANNELS = ("qk", "ov", "qk_ov")


def errorbar(ax, x, record, color, marker, label=None):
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
        "--input", type=Path, default=Path("outputs/routing_mediation.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/routing_mediation.png")
    )
    args = parser.parse_args(argv)
    summary = read_json(args.input)["summary"]
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.7), sharey=True)
    x = np.arange(len(CHANNELS))
    for ax, direction, title in (
        (axes[0], "sufficiency", "A  Bare A + rescued channel"),
        (axes[1], "necessity", "B  Rescued A + bare channel"),
    ):
        ax.axhline(
            summary["actual_anti"]["bare"]["nmse_a"]["median"],
            color=INK,
            linestyle="--",
            label="bare",
        )
        for index, (arm, label, color) in enumerate(
            zip(ARMS, LABELS, COLORS, strict=True)
        ):
            ax.axhline(
                summary[arm]["rescued"]["nmse_a"]["median"],
                color=color,
                linestyle=":",
                label=f"{label} intact",
            )
            for channel_index, channel in enumerate(CHANNELS):
                errorbar(
                    ax,
                    channel_index + 0.16 * (index - 1),
                    summary[arm][direction][channel]["nmse_a"],
                    color,
                    "o" if direction == "sufficiency" else "s",
                )
        ax.set(
            title=title,
            yscale="log",
            xticks=x,
            xticklabels=("QK", "OV", "QK + OV"),
        )
    axes[0].set_ylabel("Next-A NMSE")
    axes[1].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
