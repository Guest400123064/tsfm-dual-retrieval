"""Plot depth summaries from the Exp 10 Q/K/V and residual geometry atlas."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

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

ARMS = {
    "bare": (INK, "bare"),
    "anti_phase": (ACCENT, "anti-phase"),
    "zero": (MODEL_COLORS["ciproto"], "zero"),
    "random": (MODEL_COLORS["timestral"], "random"),
}
METRICS = ("position_deviation", "shared_step", "shared_state", "effective_rank")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/geometry_sweep.json")
    )
    parser.add_argument("--output", type=Path, default=Path("figs/geometry_depth.png"))
    parser.add_argument("--positions", action="store_true")
    parser.add_argument("--layer-time", choices=METRICS)
    args = parser.parse_args(argv)
    data = read_json(args.input)
    representations = data["design"]["representations"]
    apply_style()
    if args.layer_time:
        metric = args.layer_time
        fig, axes = plt.subplots(
            len(representations),
            len(ARMS),
            figsize=(TEXT_WIDTH, 11.5),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        for row, representation in enumerate(representations):
            arrays = {
                arm: np.asarray(
                    [
                        layer[metric]
                        for layer in data["arms"][arm]["geometry"][representation]
                    ]
                )
                for arm in ARMS
            }
            combined = np.concatenate(list(arrays.values()))
            if metric == "position_deviation":
                norm = LogNorm(vmin=1e-6, vmax=combined.max())
            elif metric in ("shared_step", "shared_state"):
                norm = Normalize(vmin=0, vmax=1)
            else:
                norm = Normalize(vmin=0, vmax=15)
            image = None
            for column, (arm, (_, label)) in enumerate(ARMS.items()):
                values = arrays[arm]
                if metric == "position_deviation":
                    values = np.clip(values, 1e-6, None)
                ax = axes[row, column]
                image = ax.imshow(
                    values,
                    origin="lower",
                    aspect="auto",
                    extent=(0.5, 16.5, -0.5, 19.5),
                    cmap="viridis",
                    norm=norm,
                )
                ax.set_xticks([1, 4, 8, 12, 16])
                ax.set_yticks([0, 5, 10, 15, 19])
                if row == 0:
                    ax.set_title(label)
                if column == 0:
                    ax.set_ylabel(f"{representation}\nLayer")
                if row == len(representations) - 1:
                    ax.set_xlabel("A position")
            assert image is not None
            fig.colorbar(image, ax=axes[row, :].tolist(), shrink=0.8, pad=0.01)
        fig.suptitle(metric.replace("_", " "))
        save_figure(fig, args.output)
        return 0
    if args.positions:
        layers = (3, 10, 18, 19)
        metrics = ("rms", "shared_step", "effective_rank", "position_deviation")
        fig, axes = plt.subplots(4, 4, figsize=(TEXT_WIDTH, 8.5), sharex=True)
        positions = np.arange(1, 17)
        for row, layer in enumerate(layers):
            for column, metric in enumerate(metrics):
                ax = axes[row, column]
                for arm, (color, label) in ARMS.items():
                    values = data["arms"][arm]["geometry"]["residual"][layer][metric]
                    ax.plot(positions, values, color=color, label=label)
                if metric == "shared_step":
                    ax.axhline(
                        data["design"]["shared_chance_baseline"],
                        color=MUTED,
                        linestyle=":",
                        linewidth=0.8,
                    )
                if metric in ("rms", "position_deviation"):
                    ax.set_yscale("log")
                ax.set_xticks([1, 4, 8, 12, 16])
                if row == 0:
                    ax.set_title(metric.replace("_", " "))
                if column == 0:
                    ax.set_ylabel(f"Layer {layer}")
                if row == 3:
                    ax.set_xlabel("Observed A patches")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        save_figure(fig, args.output)
        return 0
    fig, axes = plt.subplots(
        len(representations),
        len(METRICS),
        figsize=(TEXT_WIDTH, 11.5),
        sharex=True,
    )
    layers = np.arange(20)
    for row, representation in enumerate(representations):
        for column, metric in enumerate(METRICS):
            ax = axes[row, column]
            for arm, (color, label) in ARMS.items():
                geometry = data["arms"][arm]["geometry"][representation]
                values = [
                    np.mean(layer[metric][1:])
                    if metric == "shared_step"
                    else np.mean(layer[metric])
                    for layer in geometry
                ]
                ax.plot(layers, values, color=color, label=label)
            if metric in ("shared_step", "shared_state"):
                ax.axhline(
                    data["design"]["shared_chance_baseline"],
                    color=MUTED,
                    linestyle=":",
                    linewidth=0.8,
                )
            ax.set_xticks([0, 5, 10, 15, 19])
            if row == 0:
                ax.set_title(metric.replace("_", " "))
            if column == 0:
                ax.set_ylabel(representation)
            if row == len(representations) - 1:
                ax.set_xlabel("Layer")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
