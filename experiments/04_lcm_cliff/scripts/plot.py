"""LCM-cliff curves: NMSE vs context length L, one panel per tone pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import plotting  # noqa: E402

REFERENCE_STYLE = {"color": plotting.MUTED, "linestyle": (0, (1, 1.5))}


def cliff_figure(sweep: dict, path: Path) -> None:
    pairs = list(sweep["design"]["pairs"])
    l_grid = sweep["design"]["l_grid"]
    fig, axes = plt.subplots(
        2, 2, figsize=(plotting.TEXT_WIDTH, 4.2), sharex=True, sharey=True
    )
    for ax, arm in zip(axes.flat, pairs, strict=True):
        cells = sweep["pairs"][arm]
        lcm = cells["lcm"]
        for name in ("timestral", "ciproto"):
            med = [cells[f"L{length}"][name]["nmse_median"] for length in l_grid]
            q25 = [cells[f"L{length}"][name]["nmse_q25"] for length in l_grid]
            q75 = [cells[f"L{length}"][name]["nmse_q75"] for length in l_grid]
            color = plotting.MODEL_COLORS[name]
            ax.plot(
                l_grid,
                med,
                color=color,
                linestyle=plotting.MODEL_LINESTYLES[name],
                label=plotting.MODEL_LABELS[name],
            )
            ax.fill_between(l_grid, q25, q75, color=color, alpha=0.15, linewidth=0)
        ref = [cells[f"L{length}"]["oracle_ls"]["nmse_median"] for length in l_grid]
        ax.plot(l_grid, ref, label="oracle LS", **REFERENCE_STYLE)
        ax.axvline(lcm + 1, color=plotting.GRID, linewidth=1.0)
        ax.set_yscale("log")
        bands = cells["bands"]
        ax.set_title(
            f"{arm}: $b = ({bands[0]:.3f}, {bands[1]:.3f})$, LCM $= {lcm}$",
            fontsize=8,
        )
        ax.set_xlabel("context length $L$ (patches)")
    axes[0, 0].set_ylabel("NMSE (median, IQR)")
    axes[1, 0].set_ylabel("NMSE (median, IQR)")
    axes[0, 0].legend(loc="upper right", fontsize=6)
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
    cliff_figure(sweep, args.output_dir / "cliff.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
