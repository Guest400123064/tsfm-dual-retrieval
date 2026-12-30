"""Plot fixed-normalization controls independently of model inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.io import read_json
from retrieval.plotting import ACCENT, INK, MUTED, TEXT_WIDTH, apply_style, save_figure

ROWS = (
    (
        "Forecast self retained",
        (
            ("original_L16", "original L16", MUTED, "-"),
            ("original_diag", "original diag", MUTED, "--"),
            ("frozen_L16", "frozen L16", INK, "-"),
            ("frozen_diag", "frozen diag / L1", ACCENT, "--"),
        ),
    ),
    (
        "No forecast self",
        (
            ("frozen_L16_no_self", "L16", INK, "-"),
            ("frozen_diag_no_self", "diag", ACCENT, "--"),
            ("frozen_L1_no_self", "L1", MUTED, ":"),
        ),
    ),
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=Path("outputs/frozen_stats.json"))
    parser.add_argument("--output", type=Path, default=Path("figs/frozen_stats.png"))
    args = parser.parse_args(argv)
    data = read_json(args.input)
    bands = np.asarray(data["design"]["bands"])
    copy = np.array([float(band).is_integer() for band in bands])
    apply_style()
    fig, axes = plt.subplots(
        2, 2, figsize=(TEXT_WIDTH, 5.0), sharex="col", sharey="row"
    )
    for row, (row_label, conditions) in zip(axes, ROWS, strict=True):
        for ax, mask, kind in zip(
            row, (copy, ~copy), ("Copy", "Rotation"), strict=True
        ):
            for name, label, color, linestyle in conditions:
                errors = np.array(
                    [cell["nmse_mean"] for cell in data["conditions"][name]["cells"]]
                )
                ax.plot(
                    bands[mask],
                    errors[mask],
                    linestyle=linestyle,
                    color=color,
                    label=label,
                )
            ax.set(title=f"{kind} bands — {row_label}", yscale="log")
    for ax in axes[-1]:
        ax.set_xlabel("Band b")
    for ax in axes[:, 0]:
        ax.set_ylabel("NMSE")
    axes[0, 1].legend(fontsize=6)
    axes[1, 1].legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
