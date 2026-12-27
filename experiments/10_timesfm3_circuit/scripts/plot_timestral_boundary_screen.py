"""Plot boundary-position behaviour, exit alignment, and shallow neuron tuning."""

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/timestral_boundary_screen.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figs/timestral_boundary_screen.png"),
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 6.0))

    positions = (0, 4, 8, 12, 13, 14, 15)
    run_lengths = [15 - position for position in positions]
    random_names = [f"random_p{position}" for position in positions]
    ax = axes[0, 0]
    ax.plot(
        run_lengths,
        [data["behaviour"][name]["median"] for name in random_names],
        color=ACCENT,
        marker="o",
        label="one outlier, random",
    )
    for name, offset in (("anti_p0", 0.15), ("zero_p0", -0.15)):
        ax.scatter(
            [15 + offset],
            [data["behaviour"][name]["median"]],
            color=INK if name == "anti_p0" else MUTED,
            marker="s",
            zorder=3,
            label=name,
        )
    ax.axhline(
        data["behaviour"]["bare"]["median"],
        color=INK,
        linestyle=":",
        label="bare",
    )
    ax.set(
        title="A  Copy rescue requires a repeated run",
        xlabel="Repeated A patches after outlier",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
        ylim=(0.0015, 2),
    )
    ax.legend(fontsize=6.5)

    ax = axes[0, 1]
    ax.plot(
        run_lengths,
        [data["direction"][name]["mean_cosine"] for name in random_names],
        color=ACCENT,
        marker="o",
    )
    for name, offset in (("anti_p0", 0.15), ("zero_p0", -0.15)):
        ax.scatter(
            [15 + offset],
            [data["direction"][name]["mean_cosine"]],
            color=INK if name == "anti_p0" else MUTED,
            marker="s",
        )
    ax.set(
        title="B  Exit-direction alignment vs run length",
        xlabel="Repeated A patches after outlier",
        ylabel="Cosine to common exit direction",
        ylim=(0, 1.02),
    )

    def profile(layer: int, neuron: int):
        return next(
            item
            for item in data["top_neurons"]
            if item["layer"] == layer and item["neuron"] == neuron
        )

    ax = axes[1, 0]
    cell = profile(0, 719)
    for condition, color, offset in (
        ("bare", INK, 0),
        ("random_p0", ACCENT, 1),
        ("random_p8", MODEL_COLORS["timestral"], 0),
    ):
        values = cell["position_mean"][condition]
        ax.plot(
            np.arange(len(values)) - offset,
            values,
            color=color,
            label=condition,
        )
    ax.set(
        title="C  L0 neuron 719: persistent boundary latch",
        xlabel="Token position aligned to context start",
        ylabel="Mean SwiGLU activation",
    )
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    cell = profile(3, 1299)
    conditions = (
        "bare",
        "random_p0",
        "random_p8",
        "random_p12",
        "random_p13",
        "random_p14",
    )
    colors = (INK, ACCENT, MODEL_COLORS["timestral"], "#56B4E9", "#CC79A7", MUTED)
    for condition, color in zip(conditions, colors, strict=True):
        values = cell["position_mean"][condition]
        if condition == "bare":
            ax.plot(np.arange(len(values)), values, color=color, label=condition)
        elif condition == "random_p0":
            ax.plot(np.arange(len(values)) - 1, values, color=color, label=condition)
        elif condition == "random_p8":
            ax.plot(np.arange(len(values)) - 8, values, color=color, label=condition)
        elif condition == "random_p12":
            ax.plot(np.arange(len(values)) - 12, values, color=color, label=condition)
        elif condition == "random_p13":
            ax.plot(np.arange(len(values)) - 13, values, color=color, label=condition)
        else:
            ax.plot(np.arange(len(values)) - 14, values, color=color, label=condition)
    ax.set(
        title="D  L3 neuron 1299: run-length accumulator",
        xlabel="Tokens since outlier",
        ylabel="Mean SwiGLU activation",
    )
    ax.legend(fontsize=6.2)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
