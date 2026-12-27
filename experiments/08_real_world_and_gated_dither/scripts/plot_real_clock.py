"""Plot raw/global ECG grids and patient-wise held-out gate validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval import plotting
from retrieval.io import read_json

GRIDS = (
    "raw_native",
    "global_s28",
    "global_s30",
    "global_s32",
    "global_s34",
    "global_s36",
)
LABELS = ("raw", "28", "30", "32", "34", "36")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = read_json(args.input)
    plotting.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 2.5))
    x = np.arange(len(GRIDS))
    ax = axes[0]
    for name in data["design"]["model_configs"]:
        values = [
            data["grids"][grid]["models"][name]["bare"]["median"] for grid in GRIDS
        ]
        ax.plot(
            x,
            values,
            color=plotting.MODEL_COLORS[name],
            linestyle=plotting.MODEL_LINESTYLES[name],
            label=plotting.MODEL_LABELS[name],
        )
    for method, label in (
        ("seasonal_naive", "seasonal naive"),
        ("persistence", "persistence"),
    ):
        values = [
            data["grids"][grid].get(method, {}).get("median", np.nan) for grid in GRIDS
        ]
        ax.plot(
            x,
            values,
            color=plotting.MUTED,
            marker="o" if method == "persistence" else None,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xticks(x, LABELS)
    ax.set_xlabel("samples/beat (raw = native clock; matched cycles)")
    ax.set_ylabel("NMSE (median)")
    ax.set_title("A  Raw/global clocks", loc="left")
    ax.legend(fontsize=6)

    records = data["design"]["records"]
    for ax, name, panel in zip(
        axes[1:], ("timesfm3", "timestral"), ("B", "C"), strict=True
    ):
        bare = data["grids"]["global_s32"]["models"][name]["bare"]["per_record"]
        cv = data["gate_cv"][name]["per_grid"]["global_s32"]["per_record"]
        ax.plot(
            records,
            [bare[record]["median"] for record in records],
            color=plotting.MODEL_COLORS[name],
            label="bare",
        )
        ax.plot(
            records,
            [cv[record]["median"] for record in records],
            color=plotting.MODEL_COLORS[name],
            linestyle=(0, (3, 2)),
            marker="o",
            label="held-out gate",
        )
        ax.set_yscale("log")
        ax.set_xlabel("held-out ECG record")
        ax.set_title(f"{panel}  {plotting.MODEL_LABELS[name]}", loc="left")
        ax.legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, args.output)


if __name__ == "__main__":
    main()
