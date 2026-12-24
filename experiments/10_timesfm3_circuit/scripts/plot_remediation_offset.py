"""Plot direction consistency and held-out residual-offset transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
    data = json.loads(args.input.read_text())
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.5))
    heatmaps = (
        ("train_pairwise_cosine", "A  Training pairwise cosine"),
        ("eval_to_train_offset_cosine", "B  Held-out alignment to offset"),
    )
    for ax, (key, title) in zip(axes[0], heatmaps, strict=True):
        values = np.asarray(data["directions"][key])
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
    common = [row["common"]["median"] for row in data["layers"]]
    control = [row["random_control"]["median"] for row in data["layers"]]
    bare = data["baseline"]["bare"]["median"]
    random = data["baseline"]["random"]["median"]
    ax = axes[1, 0]
    ax.plot(layers, common, color=ACCENT, marker="o", label="common offset")
    ax.axhline(bare, color=INK, linestyle=":", label="bare")
    ax.axhline(
        random, color=MODEL_COLORS["timestral"], linestyle="--", label="random prefix"
    )
    best = int(np.argmin(common))
    ax.scatter([best], [common[best]], color=ACCENT, zorder=3)
    ax.annotate(
        f"best L{best}: {common[best]:.3f}",
        (best, common[best]),
        xytext=(7, 10),
        textcoords="offset points",
    )
    ax.set(
        title="C  Held-out common-offset transfer",
        xlabel="Injected layer",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
        ylim=(0.01, 3),
    )
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.plot(layers, control, color=MUTED, marker="o", label="random direction")
    ax.axhline(bare, color=INK, linestyle=":", label="bare")
    ax.set(
        title="D  Norm-matched random-direction control",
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
