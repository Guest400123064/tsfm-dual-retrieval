"""Plot Timestral module attribution, neuron concentration, and causal checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
        default=Path("outputs/timestral_circuit_attribution.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figs/timestral_circuit_attribution.png"),
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 6.4))

    modules = [name for name in data["modules"] if name != "input"]
    labels = [
        name.replace("_attn", " attn").replace("_mlp", " MLP").upper()
        for name in modules
    ]
    fractions = [100 * data["modules"][name]["net_fraction"] for name in modules]
    colors = [ACCENT if "mlp" in name else MUTED for name in modules]
    ax = axes[0, 0]
    ax.bar(range(len(modules)), fractions, color=colors)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set(
        title="A  L3 exit projection by module",
        xlabel="Block and module",
        ylabel="Share of net projection (%)",
        xticks=range(len(modules)),
        xticklabels=labels,
        ylim=(-5, 35),
    )
    ax.tick_params(axis="x", rotation=35)

    ax = axes[0, 1]
    for name, color, lw in (
        ("l0_mlp", MUTED, 1.2),
        ("l1_mlp", MUTED, 1.2),
        ("l2_mlp", MUTED, 1.2),
        ("l3_mlp", ACCENT, 2.0),
    ):
        rows = data["mlp_neurons"][name]["cumulative"]
        ax.plot(
            [row["k"] for row in rows],
            [100 * row["eval_positive_coverage"] for row in rows],
            color=color,
            linewidth=lw,
            marker="o",
            markersize=2.5,
            label=name.upper(),
        )
    ax.axhline(80, color=INK, linestyle=":")
    ax.set(
        title="B  MLP neuron positive coverage",
        xlabel="Top neurons ranked on training batch",
        ylabel="Held-out positive coverage (%)",
        xscale="log",
        xticks=[1, 5, 10, 50, 100, 500, 2048],
        ylim=(0, 105),
    )
    ax.legend(fontsize=6.5)

    ax = axes[1, 0]
    injection = data["neuron_interventions"]
    ablation = data["ablation_interventions"]
    categories = ["top5", "random5", "all", "baseline"]
    injected = [
        injection[0]["selected"]["median"],
        injection[0]["random_control"]["median"],
        injection[-1]["selected"]["median"],
        data["eval_baseline"]["median"],
    ]
    removed = [
        ablation[0]["selected"]["median"],
        ablation[0]["random_control"]["median"],
        ablation[-1]["selected"]["median"],
        data["anti_baseline"]["median"],
    ]
    x = np.arange(len(categories))
    width = 0.36
    ax.bar(
        x - width / 2,
        injected,
        width,
        color=ACCENT,
        label="inject into bare",
    )
    ax.bar(
        x + width / 2,
        removed,
        width,
        color=MUTED,
        label="remove from anti",
    )
    ax.set(
        title="C  L3 MLP top-5 causal intervention",
        xlabel="Neuron set",
        ylabel="Next-A NMSE (log scale)",
        yscale="log",
        xticks=x,
        xticklabels=categories,
        ylim=(0.0015, 1.5),
    )
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    baseline = data["anti_baseline"]["median"]
    rows = data["module_ablation"]
    ratios = [row["median"] / baseline for row in rows]
    colors = [ACCENT if ratio >= 3 else MUTED for ratio in ratios]
    ax.bar(range(len(rows)), ratios, color=colors)
    ax.axhline(1, color=INK, linestyle=":")
    ax.set(
        title="D  Remove one module from anti prefix",
        xlabel="Removed block/module",
        ylabel="NMSE relative to intact anti",
        xticks=range(len(rows)),
        xticklabels=[row["module"].upper() for row in rows],
    )
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
