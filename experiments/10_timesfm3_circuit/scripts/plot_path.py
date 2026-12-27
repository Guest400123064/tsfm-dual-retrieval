"""Plot Exp 10 position-specific head and residual causal tracing."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.io import read_json
from retrieval.plotting import ACCENT, INK, MUTED, TEXT_WIDTH, apply_style, save_figure

REGIONS = ("suffix", "last_input", "forecast")


def head_panel(ax, result, directions, title):
    x = np.arange(len(REGIONS))
    width = 0.32
    for index, (direction, color) in enumerate(
        zip(directions, (ACCENT, INK), strict=True)
    ):
        values = [
            result["heads"]["previous"]["patching"][region][direction]["median"]
            for region in REGIONS
        ]
        ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            color=color,
            label=direction.replace("_to_", " → "),
        )
    for arm, color in zip(directions[0].split("_to_"), (MUTED, ACCENT), strict=True):
        ax.axhline(
            result["clean"][arm]["median"], color=color, linestyle=":", linewidth=1.0
        )
    ax.set_yscale("log")
    ax.set_xticks(x, ("mixed\nsuffix", "last context\ntoken", "forecast\nqueries"))
    ax.set_ylabel("NMSE after L18H0 patch")
    ax.set_title(title, loc="left")
    ax.legend()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=Path("outputs/path_sweep.json"))
    parser.add_argument("--output", type=Path, default=Path("figs/path_evidence.png"))
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, grid = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.5))
    axes = grid.ravel()
    head_panel(
        axes[0],
        data["cycle"],
        ("base_to_swap", "swap_to_base"),
        "A  Periodic successor copying",
    )
    head_panel(
        axes[1],
        data["rescue"],
        ("prefix_to_bare", "bare_to_prefix"),
        "B  Anti-phase prefix rescue",
    )

    ax = axes[2]
    layers = np.arange(20)
    for direction, color in (("prefix_to_bare", ACCENT), ("bare_to_prefix", INK)):
        values = [
            data["residual_rescue"][str(layer)][direction]["median"] for layer in layers
        ]
        ax.plot(
            layers,
            values,
            marker="o",
            color=color,
            label=direction.replace("_to_", " → "),
        )
    for arm, color in (("bare", MUTED), ("prefix", ACCENT)):
        ax.axhline(
            data["rescue"]["clean"][arm]["median"],
            color=color,
            linestyle=":",
            linewidth=1.0,
        )
    ax.set_yscale("log")
    ax.set(xlabel="Patched residual layer", ylabel="NMSE", xticks=[0, 5, 10, 15, 19])
    ax.set_title("C  Last-context-token residual", loc="left")
    ax.legend()

    ax = axes[3]
    positions = np.arange(16)
    styles = (
        ("ablation", "base", "ablate: base", ACCENT, "-"),
        ("ablation", "swap", "ablate: swap", INK, "-"),
        ("patching", "base_to_swap", "patch: base → swap", ACCENT, "--"),
        ("patching", "swap_to_base", "patch: swap → base", INK, "--"),
    )
    for operation, arm, label, color, linestyle in styles:
        values = [
            data["cycle_upstream"][str(position)][operation][arm]["median"]
            for position in positions
        ]
        ax.plot(positions, values, color=color, linestyle=linestyle, label=label)
    ax.set_yscale("log")
    ax.set(
        xlabel="L1H7 input-token position",
        ylabel="Cycle NMSE (zoomed)",
        xticks=[0, 3, 7, 11, 15],
    )
    ax.set_title("D  L1H7 has no single-site effect", loc="left")
    ax.legend(ncol=2)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
