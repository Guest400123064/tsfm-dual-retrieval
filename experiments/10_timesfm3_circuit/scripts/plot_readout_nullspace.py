"""Plot causal readout/null-space decomposition independently of model inference."""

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

ARM_COLORS = {"random": ACCENT, "anti": MODEL_COLORS["timestral"]}


def errorbar(ax, x, record, color, marker="o", linestyle="-", **kwargs):
    median = record["median"]
    ax.errorbar(
        x,
        median,
        yerr=[[median - record["q25"]], [record["q75"] - median]],
        color=color,
        marker=marker,
        linestyle=linestyle,
        capsize=2,
        markersize=3,
        **kwargs,
    )


def plot_components(ax, record, title):
    bare = record["summary"]["bare_nmse"]["median"]
    ax.axhline(bare, color=INK, linestyle=":", label="bare")
    x = np.arange(3)
    for arm, color in ARM_COLORS.items():
        arm_record = record["summary"]["arms"][arm]
        for index, component in enumerate(("full", "visible", "null")):
            errorbar(
                ax,
                x[index] + (-0.06 if arm == "random" else 0.06),
                arm_record["components"][component]["nmse"],
                color,
                label=arm if index == 0 else None,
            )
        errorbar(
            ax,
            2.55,
            arm_record["final_readout"]["actual"]["nmse"],
            color,
            marker="s",
            linestyle=":",
        )
    ax.set(
        title=title,
        ylabel="Next-A NMSE",
        yscale="log",
        xticks=[0, 1, 2, 2.55],
        xticklabels=["full", "visible", "null", "actual\nprefix"],
    )
    ax.title.set_fontsize(8)
    ax.legend(fontsize=6)


def plot_tail_geometry(ax, models):
    for model_index, (_name, record) in enumerate(models.items()):
        for arm_index, arm in enumerate(("random", "anti")):
            x = model_index + 0.18 * (arm_index - 0.5)
            arm_record = record["summary"]["arms"][arm]
            errorbar(
                ax,
                x,
                arm_record["tail_visible_fraction"],
                ARM_COLORS[arm],
            )
            errorbar(
                ax,
                x,
                arm_record["control_tail_visible_fraction"],
                MUTED,
                marker="x",
                linestyle=":",
            )
    ax.set(
        title="C  Local tail-visible energy",
        ylabel="Visible fraction",
        yscale="log",
        xticks=range(len(models)),
        xticklabels=[
            "TimesFM L5" if name == "timesfm3" else "Timestral L3" for name in models
        ],
    )
    ax.title.set_fontsize(8)


def plot_tail_linearity(ax, models):
    for name, record in models.items():
        for arm, color in ARM_COLORS.items():
            rows = record["summary"]["arms"][arm]["scales"]
            for index, scale in enumerate((0.01, 0.1, 1.0)):
                errorbar(
                    ax,
                    scale,
                    rows[str(scale).replace(".", "p")]["linearized_relative_error"],
                    color,
                    linestyle="-" if name == "timesfm3" else "--",
                    label=f"{name} {arm}" if index == 0 else None,
                )
    ax.set(
        title="D  Tail finite-scale linearization",
        xlabel="Injection scale",
        ylabel="Relative approximation error",
        xscale="log",
        yscale="log",
        xticks=[0.01, 0.1, 1.0],
        xticklabels=["0.01", "0.1", "1"],
    )
    ax.title.set_fontsize(8)
    ax.legend(fontsize=5.5)


def plot_final_geometry(ax, models):
    for model_index, (_name, record) in enumerate(models.items()):
        for arm_index, arm in enumerate(("random", "anti")):
            for condition_index, condition in enumerate(("actual", "full")):
                x = (
                    model_index
                    + 0.18 * (arm_index - 0.5)
                    + 0.05 * (condition_index - 0.5)
                )
                errorbar(
                    ax,
                    x,
                    record["summary"]["arms"][arm]["final_readout"][condition][
                        "visible_fraction"
                    ],
                    ARM_COLORS[arm],
                    marker="o" if condition == "actual" else "s",
                )
    ax.set(
        title="E  Final-head visible energy",
        ylabel="Visible fraction",
        yscale="log",
        xticks=range(len(models)),
        xticklabels=[
            "TimesFM" if name == "timesfm3" else "Timestral" for name in models
        ],
    )
    ax.title.set_fontsize(8)


def plot_final_linearity(ax, models):
    for model_index, (_name, record) in enumerate(models.items()):
        for arm_index, arm in enumerate(("random", "anti")):
            for condition_index, condition in enumerate(("actual", "full")):
                x = (
                    model_index
                    + 0.18 * (arm_index - 0.5)
                    + 0.05 * (condition_index - 0.5)
                )
                errorbar(
                    ax,
                    x,
                    record["summary"]["arms"][arm]["final_readout"][condition][
                        "linearized_relative_error"
                    ],
                    ARM_COLORS[arm],
                    marker="o" if condition == "actual" else "s",
                )
    ax.set(
        title="F  Final-head linearization",
        ylabel="Relative approximation error",
        yscale="log",
        xticks=range(len(models)),
        xticklabels=[
            "TimesFM" if name == "timesfm3" else "Timestral" for name in models
        ],
    )
    ax.title.set_fontsize(8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/readout_nullspace.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/readout_nullspace.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    models = data["models"]
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 4.8))
    plot_components(axes[0, 0], models["timesfm3"], "A  TimesFM causal components")
    plot_components(axes[0, 1], models["timestral"], "B  Timestral causal components")
    plot_tail_geometry(axes[0, 2], models)
    plot_tail_linearity(axes[1, 0], models)
    plot_final_geometry(axes[1, 1], models)
    plot_final_linearity(axes[1, 2], models)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
