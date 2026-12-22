"""Plot Exp 07 v2: 5 parameter-matched mixers x 4 carved notches + fixed-L motifs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.plotting import TEXT_WIDTH, apply_style, save_figure

MIXER_STYLES = {
    "rope": ("2L-RoPE (bare)", "#D55E00", "-", "o"),
    "ssm": ("2L-GatedSSM", "#0072B2", "--", "s"),
    "rope_bos": ("2L-RoPE+<BOS>", "#CC79A7", "-.", "^"),
    "hybrid": ("2L-Hybrid", "#009E73", "-", "d"),
    "hybrid_bos": ("2L-Hybrid+<BOS>", "#262626", ":", "v"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    summary = data["summary"]
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.65), constrained_layout=True)

    # Panel A: Carved copy-band NMSE across all 4 notches (b=5, 7, 8, 11)
    ax = axes[0]
    notch_specs = [
        ("notch5", "5.00", "b=5"),
        ("notch7", "7.00", "b=7"),
        ("notch8", "8.00", "b=8"),
        ("notch11", "11.00", "b=11"),
    ]
    x_pos = np.arange(len(notch_specs))
    mixers = list(MIXER_STYLES.keys())
    w = 0.155
    for idx, mkey in enumerate(mixers):
        label, color, _, _ = MIXER_STYLES[mkey]
        vals = [summary[arm][mkey]["tone_nmse"][bkey] for arm, bkey, _ in notch_specs]
        ax.bar(
            x_pos + (idx - 2.0) * w,
            vals,
            width=w,
            color=color,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 3.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s[2] for s in notch_specs])
    ax.set_xlabel("Carved OOV copy band")
    ax.set_ylabel("Median NMSE (3 seeds)")
    ax.set_title("A. Carved copy notch (4 arms)")

    # Panel B: Carved notch profile for notch7 (b=5.5..9.5)
    ax = axes[1]
    bands_zoom = list(np.round(np.arange(5.5, 9.51, 0.25), 2))
    ax.axvspan(6.75, 7.5, color="#F2E6DF", alpha=0.75, zorder=0)
    for mkey, (label, color, ls, mk) in MIXER_STYLES.items():
        ys = [summary["notch7"][mkey]["tone_nmse"][f"{b:.2f}"] for b in bands_zoom]
        ax.plot(
            bands_zoom,
            ys,
            color=color,
            linestyle=ls,
            marker=mk,
            markersize=3.0,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 3.0)
    ax.set_xlabel("Frequency band $b$ (notch7)")
    ax.set_ylabel("Median NMSE")
    ax.set_title("B. Surgical notch [6.75, 7.5]")

    # Panel C: Fixed L=16 OOV white motifs K=1..7 (median across all 4 arms x 3 seeds)
    ax = axes[2]
    ks = [1, 2, 3, 4, 5, 6, 7]
    for mkey, (label, color, ls, mk) in MIXER_STYLES.items():
        ys = [
            float(
                np.median(
                    [
                        r["motif_nmse"][f"K{k}"]
                        for r in data["runs"]
                        if r["mixer"] == mkey
                    ]
                )
            )
            for k in ks
        ]
        ax.plot(ks, ys, color=color, linestyle=ls, marker=mk, label=label)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_ylim(5e-4, 3.0)
    ax.set_xlabel("OOV motif period $K$ (fixed $L=16$)")
    ax.set_ylabel("Median NMSE (12 runs)")
    ax.set_title("C. Fixed-$L$ dissociation")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=5.2)

    save_figure(fig, args.output)


if __name__ == "__main__":
    main()
