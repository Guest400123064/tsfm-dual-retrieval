"""Plot direction consistency and held-out residual-offset transfer."""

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
        "--input", type=Path, default=Path("outputs/remediation_offset.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/remediation_offset.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(3, 2, figsize=(TEXT_WIDTH, 8.25))
    heatmaps = (
        ("directions", "A  Random: held-out direction alignment"),
        ("anti_directions", "B  Anti: held-out direction alignment"),
    )
    for ax, (key, title) in zip(axes[0], heatmaps, strict=True):
        values = np.asarray(data[key]["eval_to_train_offset_cosine"])
        image = ax.imshow(
            values,
            origin="lower",
            aspect="auto",
            extent=(0.5, 16.5, -0.5, 19.5),
            vmin=0,
            vmax=1,
            cmap="viridis",
        )
        ax.set(title=title, xlabel="A position", ylabel="Layer")
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_yticks([0, 5, 10, 15, 19])
        fig.colorbar(image, ax=ax, shrink=0.8)

    layers = [row["layer"] for row in data["layers"]]
    random_common = [row["common"]["median"] for row in data["layers"]]
    anti_common = [row["common"]["median"] for row in data["anti_layers"]]
    random_at_anti_rms = [
        row["random_common_anti_rms"]["median"] for row in data["anti_layers"]
    ]
    bare = data["baseline"]["bare"]["median"]
    ax = axes[1, 0]
    ax.plot(
        layers,
        random_common,
        color=ACCENT,
        marker="o",
        label="random-derived offset",
    )
    ax.plot(
        layers,
        anti_common,
        color=MODEL_COLORS["timestral"],
        marker="o",
        label="anti-derived offset",
    )
    ax.plot(
        layers,
        random_at_anti_rms,
        color=ACCENT,
        linestyle="--",
        label="random direction @ anti RMS",
    )
    ax.axhline(bare, color=INK, linestyle=":", label="bare")
    ax.axhline(
        data["baseline"]["anti"]["median"],
        color=MODEL_COLORS["timestral"],
        linestyle=":",
        label="actual anti prefix",
    )
    best = int(np.argmin(anti_common))
    ax.scatter([best], [anti_common[best]], color=MODEL_COLORS["timestral"], zorder=3)
    ax.annotate(
        f"anti L{best}: {anti_common[best]:.3f}",
        (best, anti_common[best]),
        xytext=(7, 10),
        textcoords="offset points",
    )
    ax.set(
        title="C  Held-out common-offset transfer",
        xlabel="Injected layer",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
        ylim=(0.005, 2),
    )
    ax.legend(fontsize=6.5, loc="lower left")

    cosine = np.asarray(data["random_to_anti_offset_cosine"])
    lower, upper = np.quantile(cosine, [0.25, 0.75], axis=1)
    ax = axes[1, 1]
    ax.fill_between(layers, lower, upper, color=ACCENT, alpha=0.18, label="IQR over A")
    ax.plot(layers, np.median(cosine, axis=1), color=ACCENT, marker="o")
    ax.set(
        title="D  Random/anti offset cosine",
        xlabel="Layer",
        ylabel="Cosine (median over A positions)",
        ylim=(0, 1.02),
    )

    ax = axes[2, 0]
    scales = [row["scale"] for row in data["random_layer5_strengths"]]
    errors = [row["common"]["median"] for row in data["random_layer5_strengths"]]
    ax.plot(scales, errors, color=ACCENT, marker="o")
    ax.axhline(bare, color=INK, linestyle=":", label="bare")
    ax.set(
        title="E  Random-derived L5 strength scan",
        xlabel="Offset multiplier",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
        xticks=scales,
    )
    ax.legend(fontsize=7)

    ax = axes[2, 1]
    random_control = [row["random_control"]["median"] for row in data["layers"]]
    anti_control = [row["random_control"]["median"] for row in data["anti_layers"]]
    ax.plot(
        layers,
        random_control,
        color=MUTED,
        marker="o",
        label="Gaussian @ random RMS",
    )
    ax.plot(
        layers,
        anti_control,
        color=INK,
        linestyle="--",
        label="Gaussian @ anti RMS",
    )
    ax.axhline(bare, color=INK, linestyle=":", label="bare")
    ax.set(
        title="F  Gaussian direction controls",
        xlabel="Injected layer",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
