"""Plot causal interventions on Timestral neurons L0-719 and L3-1299."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from retrieval.io import read_json
from retrieval.plotting import (
    ACCENT,
    INK,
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
        default=Path("outputs/timestral_neuron_interventions.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figs/timestral_neuron_interventions.png"),
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.8))
    interventions = data["interventions"]

    def values(prefix, labels):
        return [
            interventions[f"{prefix}_{label}"]["stats"]["median"] for label in labels
        ]

    labels = ["719", "1299", "both", "random_l0", "random_l3", "random_both"]
    display = ["L0-719", "L3-1299", "both", "rand L0", "rand L3", "rand both"]
    ax = axes[0, 0]
    heights = values("sufficiency", labels)
    ax.bar(
        range(len(labels)), heights, color=[ACCENT, ACCENT, ACCENT, MUTED, MUTED, MUTED]
    )
    ax.axhline(data["baseline"]["bare"]["median"], color=INK, linestyle=":")
    ax.set(
        title="A  Sufficiency: inject anti activation into bare",
        xlabel="Edited neuron(s)",
        ylabel="Next-A NMSE",
        xticks=range(len(labels)),
        xticklabels=display,
        ylim=(0.98, 1.0),
    )

    labels = ["719", "1299", "both"]
    ax = axes[0, 1]
    heights = values("p14", labels)
    ax.bar(range(len(labels)), heights, color=ACCENT)
    ax.axhline(data["baseline"]["p14"]["median"], color=INK, linestyle=":")
    ax.set(
        title="B  Artificial run activation at p14",
        xlabel="Edited neuron(s)",
        ylabel="Next-A NMSE",
        xticks=range(len(labels)),
        xticklabels=["L0-719", "L3-1299", "both"],
        ylim=(1.0, 1.4),
    )

    labels = ["719", "1299", "both", "random_l0", "random_l3", "random_both"]
    ax = axes[1, 0]
    heights = values("necessity", labels)
    baseline = data["baseline"]["anti"]["median"]
    ratios = [height / baseline for height in heights]
    ax.bar(
        range(len(labels)),
        ratios,
        color=[ACCENT, ACCENT, ACCENT, MUTED, MUTED, MUTED],
    )
    ax.axhline(1, color=INK, linestyle=":")
    ax.set(
        title="C  Necessity: clamp anti activation to bare level",
        xlabel="Edited neuron(s)",
        ylabel="NMSE relative to intact anti",
        xticks=range(len(labels)),
        xticklabels=display,
        ylim=(0.98, 1.12),
    )

    ax = axes[1, 1]
    all_labels = [
        "sufficiency_719",
        "sufficiency_1299",
        "sufficiency_both",
        "p14_719",
        "p14_1299",
        "p14_both",
        "necessity_719",
        "necessity_1299",
        "necessity_both",
    ]
    changes = [interventions[name]["max_abs_prediction_change"] for name in all_labels]
    short = [name.replace("_", "\n") for name in all_labels]
    ax.bar(range(len(all_labels)), changes, color=ACCENT)
    ax.set(
        title="D  Intervention changed model output",
        xlabel="Intervention",
        ylabel="Max absolute prediction change",
        yscale="log",
        xticks=range(len(all_labels)),
        xticklabels=short,
    )
    ax.tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
