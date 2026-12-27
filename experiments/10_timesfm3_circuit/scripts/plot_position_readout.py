"""Plot the per-position repeated-patch forecast screening."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from retrieval.io import read_json
from retrieval.plotting import (
    ACCENT,
    INK,
    MODEL_COLORS,
    MUTED,
    apply_style,
    save_figure,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/position_readout_controls.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/position_readout_controls.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    styles = {
        "bare": (INK, "bare"),
        "bare_zero_gain": (MUTED, "bare + zero gain"),
        "zero": (MODEL_COLORS["ciproto"], "zero"),
        "zero_frozen": (MODEL_COLORS["chronos2"], "zero frozen"),
        "random": (MODEL_COLORS["timestral"], "random"),
        "anti_phase": (ACCENT, "anti-phase"),
    }
    for arm, (color, label) in styles.items():
        row = data["arms"][arm]
        x = row["seen_a"]
        median = [cell["median"] for cell in row["error"]]
        q25 = [cell["q25"] for cell in row["error"]]
        q75 = [cell["q75"] for cell in row["error"]]
        ax.plot(x, median, marker="o", color=color, label=label)
        ax.fill_between(x, q25, q75, color=color, alpha=0.12, linewidth=0)
    ax.set_yscale("log")
    ax.set(
        xlabel="Number of A patches observed",
        ylabel="Next-A NMSE (log scale)",
        xticks=[0, 4, 8, 12, 16],
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
