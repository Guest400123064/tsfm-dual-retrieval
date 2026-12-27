"""Plot module attribution, FFN neuron concentration, and causal injection."""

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
        "--input", type=Path, default=Path("outputs/rectifier_attribution.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/rectifier_attribution.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.7))

    components = [name for name in data["components"] if name != "input"]
    labels = [
        name.replace("l0_", "L0 ").replace("l1_", "L1 ").upper() for name in components
    ]
    fractions = [100 * data["components"][name]["net_fraction"] for name in components]
    colors = [ACCENT if "ff" in name else MUTED for name in components]
    ax = axes[0, 0]
    ax.barh(range(len(labels)), fractions, color=colors)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(
        title="A  L1 exit projection by submodule",
        xlabel="Share of net projection (%)",
    )

    for ax, name, title in zip(
        (axes[0, 1], axes[1, 0]),
        ("l0_ff", "l1_ff"),
        ("B  L0 FFN neuron concentration", "C  L1 FFN neuron concentration"),
        strict=True,
    ):
        rows = data["ffn"][name]["cumulative"]
        ks = [row["k"] for row in rows]
        coverage = [100 * row["eval_positive_coverage"] for row in rows]
        ax.plot(ks, coverage, color=ACCENT, marker="o")
        ax.axhline(80, color=INK, linestyle=":", label="80% coverage")
        ax.set(
            title=title,
            xlabel="Top neurons ranked on training batch",
            ylabel="Held-out positive coverage (%)",
            xscale="log",
            xticks=[1, 5, 10, 50, 100, 500, 1280],
            ylim=(0, 105),
        )
        ax.legend(fontsize=7)

    rows = data["neuron_interventions"]
    ks = [row["k"] for row in rows]
    selected = [row["selected"]["median"] for row in rows]
    random_rows = [row for row in rows if "random_control" in row]
    ax = axes[1, 1]
    ax.plot(ks, selected, color=ACCENT, marker="o", label="top-k FFN neurons")
    ax.plot(
        [row["k"] for row in random_rows],
        [row["random_control"]["median"] for row in random_rows],
        color=MUTED,
        marker="s",
        label="random-k neurons",
    )
    ax.axhline(
        data["eval_baseline"]["median"],
        color=INK,
        linestyle=":",
        label="bare",
    )
    ax.set(
        title="D  Causal L1 neuron injection",
        xlabel="Injected neurons",
        ylabel="Next-A NMSE (log scale)",
        xscale="log",
        xticks=[10, 50, 100, 500, 1280],
        yscale="log",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
