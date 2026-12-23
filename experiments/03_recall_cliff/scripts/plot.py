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


def induction_figure(sweep: dict, path: Path) -> None:
    design = sweep["design"]
    labels = {
        "induction": "Induction",
        "query_swap": "Query swap",
        "successor_swap": "Successor swap",
    }
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 2.3), sharey=True)
    for ax, arm in zip(axes, labels, strict=True):
        result = sweep["arms"][arm]
        ordered = sorted(
            design["arm_positions"][arm], key=lambda p: design["length"] - 1 - p
        )
        lags = [design["length"] - 1 - p for p in ordered]
        for name in design["models"]:
            cells = [result["positions"][f"P{p}"][name] for p in ordered]
            median = [entry["nmse_median"] for entry in cells]
            q25 = [entry["nmse_q25"] for entry in cells]
            q75 = [entry["nmse_q75"] for entry in cells]
            color = plotting.MODEL_COLORS[name]
            ax.plot(
                lags,
                median,
                color=color,
                linestyle=plotting.MODEL_LINESTYLES[name],
                label=plotting.MODEL_LABELS[name],
            )
            ax.fill_between(lags, q25, q75, color=color, alpha=0.15, linewidth=0)
        fixed = result["fixed_lag"]
        ax.axhline(fixed["nmse_median"], label="best fixed lag", **REFERENCE_STYLE)
        ax.set_yscale("log")
        ax.set_xticks(lags)
        ax.set_title(labels[arm], fontsize=8)
        ax.set_xlabel("query lag (patches)")
    axes[0].set_ylabel("NMSE (median, IQR)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, path)


def support_figure(sweep: dict, path: Path) -> None:
    design = sweep["design"]
    fig, axes = plt.subplots(
        1, len(design["models"]), figsize=(plotting.TEXT_WIDTH, 2.4), sharey=True
    )
    axes = (axes,) if len(design["models"]) == 1 else axes
    ordered = sorted(design["primary"], key=lambda p: design["length"] - 1 - p)
    lags = [design["length"] - 1 - p for p in ordered]
    for ax, name in zip(axes, design["models"], strict=True):
        for arm, label, color, linestyle in (
            ("induction", "sparse A→B", plotting.MUTED, ":"),
            ("supported", "supported A→B", plotting.MODEL_COLORS[name], "-"),
            (
                "supported_successor_swap",
                "supported A→Q",
                plotting.MODEL_COLORS[name],
                "--",
            ),
        ):
            cells = [sweep["arms"][arm]["by_primary"][str(p)][name] for p in ordered]
            ax.plot(
                lags,
                [entry["nmse_median"] for entry in cells],
                color=color,
                linestyle=linestyle,
                label=label,
            )
            if arm == "supported":
                ax.fill_between(
                    lags,
                    [entry["nmse_q25"] for entry in cells],
                    [entry["nmse_q75"] for entry in cells],
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )
        fixed = sweep["arms"]["supported"]["fixed_lag"]
        ax.axhline(fixed["nmse_median"], label="best fixed lag", **REFERENCE_STYLE)
        ax.set_yscale("log")
        ax.set_xticks(lags)
        ax.set_title(plotting.MODEL_LABELS[name], fontsize=8)
        ax.set_xlabel("primary query lag (patches)")
    axes[0].set_ylabel("NMSE (median, IQR)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, path)


def position_lag_figure(sweep: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(plotting.TEXT_WIDTH, 2.3), sharey=True)
    for ax, arm in zip(axes, ("early_anchor", "fixed_lag7"), strict=True):
        cells = sweep["design"]["grids"][arm]
        x_values = [
            length - 1 - p if arm == "early_anchor" else p for p, length in cells
        ]
        for name in sweep["design"]["models"]:
            entries = [
                sweep["arms"][arm][f"A{p}_L{length}"][name] for p, length in cells
            ]
            median = [entry["nmse_median"] for entry in entries]
            q25 = [entry["nmse_q25"] for entry in entries]
            q75 = [entry["nmse_q75"] for entry in entries]
            color = plotting.MODEL_COLORS[name]
            ax.plot(
                x_values,
                median,
                color=color,
                linestyle=plotting.MODEL_LINESTYLES[name],
                label=plotting.MODEL_LABELS[name],
            )
            ax.fill_between(x_values, q25, q75, color=color, alpha=0.15, linewidth=0)
        ax.set_yscale("log")
        ax.set_xticks(x_values)
        if arm == "early_anchor":
            ax.set_title("Early anchor (bigram at patch 0)", fontsize=8)
            ax.set_xlabel("query lag (patches)")
        else:
            ax.set_title("Fixed query lag = 7", fontsize=8)
            ax.set_xlabel("bigram absolute position")
    axes[0].set_ylabel("NMSE (median, IQR)")
    axes[0].legend(fontsize=6)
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
    parser.add_argument(
        "--induction-sweep",
        type=Path,
        default=HERE.parent / "outputs/induction_sweep.json",
    )
    parser.add_argument(
        "--induction-support-sweep",
        type=Path,
        default=HERE.parent / "outputs/induction_support_sweep.json",
    )
    parser.add_argument(
        "--position-lag-sweep",
        type=Path,
        default=HERE.parent / "outputs/position_lag_sweep.json",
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
    if args.induction_sweep.exists():
        induction_figure(
            json.loads(args.induction_sweep.read_text()),
            args.output_dir / "induction.png",
        )
    if args.induction_support_sweep.exists():
        support_figure(
            json.loads(args.induction_support_sweep.read_text()),
            args.output_dir / "induction_support.png",
        )
    if args.position_lag_sweep.exists():
        position_lag_figure(
            json.loads(args.position_lag_sweep.read_text()),
            args.output_dir / "induction_position_lag.png",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
