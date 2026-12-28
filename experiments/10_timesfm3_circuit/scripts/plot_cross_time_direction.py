"""Plot cross-position direction similarity and offset magnitude."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.io import read_json
from retrieval.plotting import (
    ACCENT,
    MODEL_COLORS,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/cross_time_direction.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/cross_time_direction.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 4.8))
    panels = (
        (data["timesfm3"]["random"], 5, "A  TimesFM\nrandom L5"),
        (data["timesfm3"]["anti"], 5, "B  TimesFM\nanti L5"),
        (data["timestral"]["plus"]["random"], 3, "C  Timestral+\nrandom L3"),
        (data["timestral"]["plus"]["anti"], 3, "D  Timestral+\nanti L3"),
    )
    for ax, (record, layer, title) in zip(axes[0], panels, strict=True):
        image = ax.imshow(
            np.asarray(record["cosine"])[layer],
            origin="lower",
            extent=(0.5, 16.5, 0.5, 16.5),
            vmin=0.6,
            vmax=1,
            cmap="viridis",
        )
        ax.set(title=title, xlabel="A position", ylabel="A position")
        ax.title.set_fontsize(8)
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_yticks([1, 4, 8, 12, 16])
        fig.colorbar(image, ax=ax, shrink=0.75)

    groups = (
        (data["timesfm3"], (1, 5), "E  Offset RMS", "F  Adjacent cosine"),
        (
            data["timestral"]["plus"],
            (2, 3),
            "G  Offset RMS",
            "H  Adjacent cosine",
        ),
    )
    for column, (records, layers, rms_title, cosine_title) in enumerate(groups):
        base = 2 * column
        for metric, ax, title, ylabel in (
            ("offset_rms", axes[1, base], rms_title, "Offset RMS"),
            (
                "adjacent_cosine",
                axes[1, base + 1],
                cosine_title,
                "Adjacent-position cosine",
            ),
        ):
            for arm, color in (
                ("random", ACCENT),
                ("anti", MODEL_COLORS["timestral"]),
            ):
                values = np.asarray(records[arm][metric])
                positions = np.arange(1, values.shape[1] + 1)
                for layer, linestyle in zip(layers, ("--", "-"), strict=True):
                    ax.plot(
                        positions,
                        values[layer],
                        color=color,
                        linestyle=linestyle,
                        label=f"{arm} L{layer}",
                    )
            ax.set(
                title=title,
                xlabel="A position",
                ylabel=ylabel,
                xticks=[1, 4, 8, 12, 16],
            )
            ax.legend(fontsize=5.5)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
