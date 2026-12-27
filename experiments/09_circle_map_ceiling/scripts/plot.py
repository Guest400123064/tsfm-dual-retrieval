"""Plot Experiment 09: circle-map phase-modulation ceiling."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from retrieval.io import read_json
from retrieval.plotting import (
    INK,
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_LINESTYLES,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

BETAS = (0.15, 0.30, 0.45)
M_GRID = (0, 1, 2, 3)
MODEL_MARKERS = {
    "timestral": "o",
    "timesfm3": "s",
    "chronos2": "^",
    "ciproto": "d",
}


def _cell(data: dict, m: int, beta: float) -> dict:
    return data["cells"][f"m{m}_beta{beta:.2f}"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.35), constrained_layout=True)

    baseline_styles = {
        "local_const_freq": (
            "Local const-freq (last 2 patches)",
            INK,
            "--",
            "x",
        ),
        "harmonic_oracle": ("Harmonic-map oracle", "#8C8C8C", ":", "+"),
    }

    for ax, m, letter in zip(axes.flat, M_GRID, ("A", "B", "C", "D"), strict=True):
        for name in ("timestral", "timesfm3", "chronos2", "ciproto"):
            ys = [_cell(data, m, beta)["models"][name]["median"] for beta in BETAS]
            ax.plot(
                BETAS,
                ys,
                color=MODEL_COLORS[name],
                linestyle=MODEL_LINESTYLES[name],
                marker=MODEL_MARKERS[name],
                markersize=4,
                label=MODEL_LABELS[name],
            )
        for key, (label, color, linestyle, marker) in baseline_styles.items():
            ys = [_cell(data, m, beta)["baselines"][key]["median"] for beta in BETAS]
            ax.plot(
                BETAS,
                ys,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=4,
                linewidth=1.1,
                label=label,
            )
        ax.set_yscale("log")
        all_y = [
            _cell(data, m, beta)["models"][name]["median"]
            for beta in BETAS
            for name in ("timestral", "timesfm3", "chronos2", "ciproto")
        ] + [
            _cell(data, m, beta)["baselines"][key]["median"]
            for beta in BETAS
            for key in baseline_styles
        ]
        positive = [value for value in all_y if value > 0]
        ax.set_ylim(min(positive) * 0.4, max(positive) * 3.0)
        ax.set_xticks(BETAS)
        ax.set_xticklabels([f"{beta:.2f}" for beta in BETAS])
        ax.set_xlabel("Modulation scale $\\beta$")
        ax.set_ylabel("Median NMSE")
        carrier = [
            _cell(data, m, beta)["spectral"]["carrier_power_fraction"] for beta in BETAS
        ]
        lo, hi = 100.0 * min(carrier), 100.0 * max(carrier)
        carrier_text = (
            f"carrier {lo:.1f}%" if hi - lo < 0.05 else f"carrier {lo:.1f}–{hi:.1f}%"
        )
        ax.text(
            0.03,
            0.96,
            carrier_text,
            transform=ax.transAxes,
            va="top",
            fontsize=6.2,
            color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
        harmonic_text = (
            "pure carrier" if m == 0 else f"{m} harmonic{'s' if m > 1 else ''}"
        )
        ax.set_title(f"{letter}. $m={m}$ ({harmonic_text})")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        fontsize=6.5,
    )
    save_figure(fig, args.output)


if __name__ == "__main__":
    main()
