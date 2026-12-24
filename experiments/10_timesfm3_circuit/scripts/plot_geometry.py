"""Plot depth summaries from the Exp 10 Q/K/V and residual geometry atlas."""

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
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text())
    representations = data["design"]["representations"]
    apply_style()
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
