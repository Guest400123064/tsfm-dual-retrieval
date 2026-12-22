"""Plot Experiment 07: 4-mixer controlled pretraining (notch swap + OOV motifs)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.plotting import TEXT_WIDTH, apply_style, save_figure

MIXER_STYLES = {
    "rope": ("2L-RoPE (bare)", "#D55E00", "-", "o"),
    "ssm": ("2L-SSM (complex)", "#0072B2", "--", "s"),
    "rope_bos": ("2L-RoPE + <BOS>", "#CC79A7", "-.", "^"),
    "hybrid": ("2L-Hybrid (SSM+RoPE)", "#009E73", "-", "d"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    summary = data["summary"]
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.55), constrained_layout=True)

    # Panel A & B: Band-grid NMSE around the carved notch (5.5..9.5)
    bands_zoom = list(np.round(np.arange(5.5, 9.51, 0.25), 2))
    for ax, arm, notch, title in (
        (axes[0], "notch7", (6.75, 7.5), "A. Carved notch [6.75, 7.5]"),
        (axes[1], "notch8", (7.75, 8.5), "B. Carved notch [7.75, 8.5]"),
    ):
        ax.axvspan(notch[0], notch[1], color="#F2E6DF", alpha=0.75, zorder=0)
        for mkey, (label, color, ls, mk) in MIXER_STYLES.items():
            ys = [summary[arm][mkey]["tone_nmse"][f"{b:.2f}"] for b in bands_zoom]
            ax.plot(
                bands_zoom,
                ys,
                color=color,
                linestyle=ls,
                marker=mk,
                markersize=3.2,
                label=label,
            )
        ax.set_yscale("log")
        ax.set_ylim(2e-4, 2.0)
        ax.set_xlabel("Frequency band $b$ (cycles/patch)")
        ax.set_ylabel("Median NMSE")
        ax.set_title(title)
        if arm == "notch7":
            ax.legend(loc="lower left", fontsize=5.6)

    # Panel C: OOV white motif cycles K=1..16 (averaged across notch7)
    ax = axes[2]
    ks = [1, 2, 4, 8, 16]
    for mkey, (label, color, ls, mk) in MIXER_STYLES.items():
        ys = [summary["notch7"][mkey]["motif_nmse"][f"K{k}"] for k in ks]
        ax.plot(ks, ys, color=color, linestyle=ls, marker=mk, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(5e-4, 2.0)
    ax.set_xlabel("OOV white motif period $K$")
    ax.set_ylabel("Median NMSE")
    ax.set_title("C. OOV motif copy ($K=1..16$)")

    save_figure(fig, args.output)


if __name__ == "__main__":
    main()
