"""Plot Timestral common-direction concentration, alignment, and causal transfer."""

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
        "--input", type=Path, default=Path("outputs/timestral_common_direction.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/timestral_common_direction.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 6.2))
    plus = next(branch for branch in data["branches"] if branch["name"] == "plus")
    panels = (
        ("train_common_energy", "A  Plus-branch common energy"),
        ("eval_to_train_offset_cosine", "B  Plus-branch held-out alignment"),
    )
    for ax, (key, title) in zip(axes[0], panels, strict=True):
        values = np.asarray(plus["random_directions"][key])
        image = ax.imshow(
            values,
            origin="lower",
            aspect="auto",
            extent=(0.5, 16.5, -0.5, 23.5),
            vmin=0,
            vmax=1,
            cmap="viridis",
        )
        ax.set(title=title, xlabel="A position", ylabel="Block")
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_yticks([0, 4, 8, 12, 16, 20, 23])
        fig.colorbar(image, ax=ax, shrink=0.8)

    ax = axes[1, 0]
    for branch, color, linestyle in (
        ("plus", ACCENT, "-"),
        ("mirror", INK, "--"),
    ):
        record = next(item for item in data["branches"] if item["name"] == branch)
        values = np.asarray(record["random_to_anti_offset_cosine"])
        lower, upper = np.quantile(values, [0.25, 0.75], axis=1)
        layers = np.arange(values.shape[0])
        ax.fill_between(layers, lower, upper, color=color, alpha=0.12)
        ax.plot(
            layers,
            np.median(values, axis=1),
            color=color,
            linestyle=linestyle,
            label=branch,
        )
    ax.set(
        title="C  Random/anti offset agreement",
        xlabel="Block",
        ylabel="Cosine (median over A positions)",
        xticks=[0, 4, 8, 12, 16, 20, 23],
        ylim=(0.96, 1.002),
    )
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    rows = data["layers"]
    layers = [row["layer"] for row in rows]
    ax.plot(
        layers,
        [row["random"]["median"] for row in rows],
        color=ACCENT,
        marker="o",
        markersize=3,
        label="random-derived",
    )
    ax.plot(
        layers,
        [row["anti"]["median"] for row in rows],
        color=MODEL_COLORS["timestral"],
        marker="o",
        markersize=3,
        label="anti-derived",
    )
    ax.plot(
        layers,
        [row["random_random_control"]["median"] for row in rows],
        color=MUTED,
        linestyle="--",
        label="Gaussian @ random RMS",
    )
    ax.plot(
        layers,
        [row["anti_random_control"]["median"] for row in rows],
        color=INK,
        linestyle="--",
        label="Gaussian @ anti RMS",
    )
    ax.axhline(
        data["baseline"]["bare"]["median"],
        color=INK,
        linestyle=":",
        label="bare",
    )
    ax.axhline(
        data["baseline"]["anti"]["median"],
        color=MODEL_COLORS["timestral"],
        linestyle=":",
        label="actual prefix",
    )
    ax.set(
        title="D  Held-out causal offset transfer",
        xlabel="Injected block",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
        xticks=[0, 4, 8, 12, 16, 20, 23],
        ylim=(0.0015, 2),
    )
    ax.legend(fontsize=6.2, ncol=2)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
