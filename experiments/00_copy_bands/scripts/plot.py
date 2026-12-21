"""Copy-band NMSE curves and example forecasts."""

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

TAIL = 64


def nmse_figure(sweep: dict, path: Path) -> None:
    bands = np.asarray(sweep["design"]["bands"])
    fig, ax = plt.subplots(figsize=(plotting.COLUMN_WIDTH, 2.4))
    for band in bands:
        if float(band).is_integer():
            ax.axvline(band, color=plotting.GRID, linewidth=0.8, zorder=0)
    for name, model in sweep["models"].items():
        nmse = [cell["nmse_mean"] for cell in model["cells"]]
        ax.plot(
            bands,
            nmse,
            color=plotting.MODEL_COLORS[name],
            linestyle=plotting.MODEL_LINESTYLES[name],
            label=plotting.MODEL_LABELS[name],
        )
    ax.set_yscale("log")
    ax.set_xlabel("band $b$ (cycles per 32 samples)")
    ax.set_ylabel("NMSE")
    ax.legend()
    fig.tight_layout()
    plotting.save_figure(fig, path)


def examples_figure(sweep: dict, path: Path) -> None:
    names = list(sweep["models"])
    band_keys = list(sweep["models"][names[0]]["examples"])
    fig, axes = plt.subplots(
        1, len(band_keys), figsize=(plotting.TEXT_WIDTH, 1.9), sharey=True
    )
    t_context = np.arange(-TAIL, 0)
    first = sweep["models"][names[0]]["examples"][band_keys[0]]
    t_target = np.arange(len(first["target"]))
    for ax, key in zip(axes, band_keys, strict=True):
        band = float(key)
        for name in names:
            ex = sweep["models"][name]["examples"][key]
            if name == names[0]:
                ax.plot(
                    t_context,
                    ex["context"][-TAIL:],
                    color=plotting.MUTED,
                    linewidth=1.0,
                )
                ax.plot(t_target, ex["target"], color=plotting.INK, linewidth=1.4)
            ax.plot(
                t_target,
                ex["prediction"],
                color=plotting.MODEL_COLORS[name],
                linestyle=plotting.MODEL_LINESTYLES[name],
                linewidth=1.2,
                label=plotting.MODEL_LABELS[name],
            )
        kind = "copy" if band.is_integer() else "rotation"
        ax.set_title(f"$b = {band:g}$ ({kind})", fontsize=8)
        ax.set_xlabel("sample")
        ax.axvline(0, color=plotting.GRID, linewidth=0.8)
    axes[0].set_ylabel("$x(t)$")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.extend(
        [
            plt.Line2D([], [], color=plotting.MUTED, linewidth=1.0),
            plt.Line2D([], [], color=plotting.INK, linewidth=1.4),
        ]
    )
    labels.extend(["context", "target"])
    fig.legend(handles, labels, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    nmse_figure(sweep, args.output_dir / "nmse.png")
    examples_figure(sweep, args.output_dir / "examples.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
