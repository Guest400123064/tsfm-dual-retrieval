"""Condition NMSE curves and the ci-proto charging curve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import plotting  # noqa: E402

L_GRID = (1, 2, 4, 8, 16)

CONDITION_STYLES = {
    "L16": {"linestyle": "-", "label": "$L=16$"},
    "L1": {"linestyle": (0, (1, 1.5)), "label": "$L=1$"},
    "diag": {"linestyle": (0, (4, 2)), "label": "diagonal mask, $L=16$"},
}


def conditions_figure(sweep: dict, path: Path) -> None:
    bands = np.asarray(sweep["design"]["bands"])
    fig, axes = plt.subplots(1, 2, figsize=(plotting.TEXT_WIDTH, 2.4), sharey=True)
    for ax, name in zip(axes, ("timestral", "ciproto"), strict=True):
        color = plotting.MODEL_COLORS[name]
        for band in bands:
            if float(band).is_integer():
                ax.axvline(band, color=plotting.GRID, linewidth=0.8, zorder=0)
        for tag, style in CONDITION_STYLES.items():
            cond = sweep["models"][name]["conditions"].get(tag)
            if cond is None:
                continue
            nmse = [cell["nmse_mean"] for cell in cond["cells"]]
            ax.plot(bands, nmse, color=color, **style)
        ax.set_yscale("log")
        ax.set_xlabel("band $b$ (cycles per 32 samples)")
        ax.set_title(plotting.MODEL_LABELS[name], fontsize=8)
    axes[0].set_ylabel("NMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    plotting.save_figure(fig, path)


def charging_figure(sweep: dict, path: Path) -> None:
    conds = sweep["models"]["ciproto"]["conditions"]
    tags = [f"L{n_patches}" for n_patches in L_GRID]
    bands = np.asarray(sweep["design"]["bands"])
    nmse = {
        tag: np.asarray([cell["nmse_mean"] for cell in conds[tag]["cells"]])
        for tag in tags
    }
    copy_idx = [i for i, b in enumerate(bands) if float(b).is_integer()]
    rot_idx = [i for i, b in enumerate(bands) if not float(b).is_integer()]
    xs = np.asarray(L_GRID)
    fig, ax = plt.subplots(figsize=(plotting.COLUMN_WIDTH, 2.4))
    for i in copy_idx:
        label = "$b=7$" if bands[i] == 7.0 else None
        color = plotting.ACCENT if bands[i] == 7.0 else plotting.MUTED
        zorder = 3 if bands[i] == 7.0 else 1
        ax.plot(
            xs,
            [nmse[tag][i] for tag in tags],
            color=color,
            linewidth=1.0,
            alpha=1.0 if bands[i] == 7.0 else 0.5,
            zorder=zorder,
            label=label,
        )
    median_rot = [float(np.median(nmse[tag][rot_idx])) for tag in tags]
    ax.plot(
        xs,
        median_rot,
        color=plotting.MODEL_COLORS["ciproto"],
        linestyle=(0, (4, 2)),
        label="rotation bands (median)",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n_patches) for n_patches in L_GRID])
    ax.set_xlabel("context length $L$ (patches)")
    ax.set_ylabel("NMSE")
    ax.legend()
    fig.tight_layout()
    plotting.save_figure(fig, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sweep", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    sweep = json.loads(args.sweep.read_text())
    plotting.apply_style()
    conditions_figure(sweep, args.output_dir / "nmse_conditions.png")
    charging_figure(sweep, args.output_dir / "charging.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
