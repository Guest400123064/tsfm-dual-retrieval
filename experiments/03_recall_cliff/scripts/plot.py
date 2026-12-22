"""Recall-cliff curves: NMSE vs context length L, panels per (arm, M)."""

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
    arms = list(sweep["design"]["arms"])
    m_grid = sweep["design"]["m_grid"]
    l_grid = sweep["design"]["l_grid"]
    fig, axes = plt.subplots(
        len(arms),
        len(m_grid),
        figsize=(plotting.TEXT_WIDTH, 4.0),
        sharex=True,
        sharey=True,
    )
    for row, arm in enumerate(arms):
        for col, m in enumerate(m_grid):
            ax = axes[row, col]
            cells = sweep["arms"][arm][f"M{m}"]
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
            ax.axvline(m + 1, color=plotting.GRID, linewidth=1.0)
            ax.set_yscale("log")
            if row == 0:
                ax.set_title(
                    f"$M = {m}$, $b = {sweep['design']['arms'][arm]:g} + 1/{m}$",
                    fontsize=8,
                )
            if col == 0:
                ax.set_ylabel(f"{arm}\nNMSE (median, IQR)")
            if row == len(arms) - 1:
                ax.set_xlabel("context length $L$ (patches)")
    axes[0, 0].legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, path)


def motif_figure(sweep: dict, path: Path) -> None:
    m_grid = sweep["design"]["m_grid"]
    fig, axes = plt.subplots(
        1, len(m_grid), figsize=(plotting.TEXT_WIDTH, 2.3), sharey=True
    )
    for ax, m in zip(axes, m_grid, strict=True):
        cells = sweep["m"][f"M{m}"]
        l_grid = sorted(int(label[1:]) for label in cells)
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
        ref = [cells[f"L{length}"]["oracle_nn"]["nmse_median"] for length in l_grid]
        ax.plot(l_grid, ref, label="oracle NN", **REFERENCE_STYLE)
        ax.axvline(m + 1, color=plotting.GRID, linewidth=1.0)
        ax.set_yscale("log")
        ax.set_title(f"$M = {m}$ (white motifs)", fontsize=8)
        ax.set_xlabel("context length $L$ (patches)")
    axes[0].set_ylabel("NMSE (median, IQR)")
    axes[0].legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sweep", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    parser.add_argument(
        "--motif-sweep", type=Path, default=HERE.parent / "outputs/motif_sweep.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    sweep = json.loads(args.sweep.read_text())
    plotting.apply_style()
    cliff_figure(sweep, args.output_dir / "cliff.png")
    if args.motif_sweep.exists():
        motif_figure(
            json.loads(args.motif_sweep.read_text()),
            args.output_dir / "cliff_motif.png",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
