"""Plot the per-position repeated-patch forecast screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from retrieval.plotting import (
    ACCENT,
    INK,
    MODEL_COLORS,
    apply_style,
    save_figure,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/position_readout.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figs/position_readout.png")
    )
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text())
    apply_style()
    fig, ax = plt.subplots(figsize=(3.25, 3.1))
    styles = {
        "bare": (INK, "bare"),
        "anti_phase": (ACCENT, "anti-phase"),
        "zero": (MODEL_COLORS["ciproto"], "zero"),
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
