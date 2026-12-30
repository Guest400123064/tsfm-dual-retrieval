"""Plot held-out global-direction geometry and any-position causal transfer."""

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


def plot_geometry(ax, record, arms, title):
    positions = np.arange(1, 17)
    for arm, color in arms:
        rows = record[arm]["eval_to_global_cosine"]
        median = [row["median"] for row in rows]
        lower = [row["q25"] for row in rows]
        upper = [row["q75"] for row in rows]
        ax.fill_between(positions, lower, upper, color=color, alpha=0.15)
        ax.plot(positions, median, color=color, marker="o", markersize=3, label=arm)
    ax.set(title=title, xlabel="A position", ylabel="Cosine to global direction")
    ax.title.set_fontsize(8)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.legend(fontsize=6)


def plot_behavior(ax, record, arm, color, title):
    positions = np.arange(1, 17)
    rows = record["arms"][arm]["positions"]
    for kind, label, linestyle, line_color in (
        ("position_specific", "position-specific", "-", color),
        ("global_vector", "global vector", "--", MUTED),
        (
            "global_direction_position_rms",
            "global direction + position RMS",
            "--",
            color,
        ),
    ):
        ax.plot(
            positions,
            [row[kind]["median"] for row in rows],
            color=line_color,
            linestyle=linestyle,
            label=label,
        )
    ax.plot(
        positions,
        [row[arm]["median"] for row in record["baselines"]],
        color=color,
        linestyle=":",
        label=f"actual {arm} prefix",
    )
    ax.plot(
        positions,
        [row["bare"]["median"] for row in record["baselines"]],
        color=INK,
        linestyle=":",
        label="bare",
    )
    ax.set(
        title=title,
        xlabel="Observed A patches",
        ylabel="Next-A NMSE (median)",
        yscale="log",
        xticks=[1, 4, 8, 12, 16],
    )
    ax.title.set_fontsize(8)
    ax.legend(fontsize=5.5)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/global_direction_generalization.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figs/global_direction_generalization.png"),
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 4.8))
    plot_geometry(
        axes[0, 0],
        {arm: data["timesfm3"]["arms"][arm]["geometry"] for arm in ("random", "anti")},
        (("random", ACCENT), ("anti", MODEL_COLORS["timestral"])),
        "A  TimesFM L5\nheld-out cosine",
    )
    plot_geometry(
        axes[0, 1],
        data["timestral"]["branches"]["plus"],
        (("random", ACCENT), ("anti", MODEL_COLORS["timestral"])),
        "B  Timestral+ L3\nheld-out cosine",
    )
    plot_behavior(
        axes[0, 2], data["timesfm3"], "random", ACCENT, "C  TimesFM\nrandom-derived"
    )
    plot_behavior(
        axes[1, 0],
        data["timesfm3"],
        "anti",
        MODEL_COLORS["timestral"],
        "D  TimesFM\nanti-derived",
    )
    plot_behavior(
        axes[1, 1], data["timestral"], "random", ACCENT, "E  Timestral\nrandom-derived"
    )
    plot_behavior(
        axes[1, 2],
        data["timestral"],
        "anti",
        MODEL_COLORS["timestral"],
        "F  Timestral\nanti-derived",
    )
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
