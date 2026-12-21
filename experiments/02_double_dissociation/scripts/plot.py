"""Dissociation curves (NMSE vs K per construction) and example forecasts."""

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

from retrieval import motifs, plotting  # noqa: E402

K_GRID = (1, 2, 4, 8, 16, 32)

BASELINE_STYLE = {"color": plotting.MUTED, "linestyle": (0, (1, 1.5))}


def dissociation_figure(sweep: dict, path: Path) -> None:
    constructions = sweep["design"]["constructions"]
    fig, axes = plt.subplots(
        1, len(constructions), figsize=(plotting.TEXT_WIDTH, 2.3), sharey=True
    )
    for ax, kind in zip(axes, constructions, strict=True):
        cells = sweep["constructions"][kind]
        for name, style_key in (("timestral", "timestral"), ("ciproto", "ciproto")):
            med = [cells[f"K{k}"][name]["nmse_median"] for k in K_GRID]
            q25 = [cells[f"K{k}"][name]["nmse_q25"] for k in K_GRID]
            q75 = [cells[f"K{k}"][name]["nmse_q75"] for k in K_GRID]
            color = plotting.MODEL_COLORS[style_key]
            ax.plot(
                K_GRID,
                med,
                color=color,
                linestyle=plotting.MODEL_LINESTYLES[style_key],
                label=plotting.MODEL_LABELS[name],
            )
            ax.fill_between(K_GRID, q25, q75, color=color, alpha=0.15, linewidth=0)
        pers = [cells[f"K{k}"]["persistence"]["nmse_median"] for k in K_GRID]
        ax.plot(K_GRID, pers, label="persistence", **BASELINE_STYLE)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(K_GRID)
        ax.set_xticklabels([str(k) for k in K_GRID])
        ax.set_xlabel("cycle length $K$ (motifs)")
        ax.set_title(kind, fontsize=8)
    axes[0].set_ylabel("NMSE (median, IQR)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    plotting.save_figure(fig, path)


def examples_figure(sweep: dict, forecasts: Path, path: Path) -> None:
    data = np.load(forecasts)
    kind = "white"
    seeds_0 = 0
    panels = (1, 4, 32)
    names = ("timestral", "ciproto")
    fig, axes = plt.subplots(
        1, len(panels), figsize=(plotting.TEXT_WIDTH, 1.9), sharey=True
    )
    tail = 64
    for ax, k in zip(axes, panels, strict=True):
        context, target = motifs.cycle_sequence(
            kind, k, seed=motifs.sequence_seed(kind, k, seeds_0)
        )
        t_context = np.arange(-tail, 0)
        t_target = np.arange(len(target))
        ax.plot(t_context, context[-tail:], color=plotting.MUTED, linewidth=0.8)
        ax.plot(t_target, target, color=plotting.INK, linewidth=1.2)
        for name in names:
            prediction = data[f"{name}_{kind}_K{k}"][seeds_0]
            ax.plot(
                t_target,
                prediction,
                color=plotting.MODEL_COLORS[name],
                linestyle=plotting.MODEL_LINESTYLES[name],
                linewidth=1.0,
                label=plotting.MODEL_LABELS[name],
            )
        ax.axvline(0, color=plotting.GRID, linewidth=0.8)
        ax.set_title(f"$K = {k}$ (white)", fontsize=8)
        ax.set_xlabel("sample")
    axes[0].set_ylabel("$x(t)$")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    plotting.save_figure(fig, path)


def controls_figure(controls: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(plotting.TEXT_WIDTH, 2.3))
    ax = axes[0]
    fixed = controls["fixed_length"]
    ks = [int(label[1:]) for label in fixed]
    for name in ("timestral", "ciproto"):
        med = [fixed[f"K{k}"][name]["nmse_median"] for k in ks]
        q25 = [fixed[f"K{k}"][name]["nmse_q25"] for k in ks]
        q75 = [fixed[f"K{k}"][name]["nmse_q75"] for k in ks]
        color = plotting.MODEL_COLORS[name]
        ax.plot(
            ks,
            med,
            color=color,
            linestyle=plotting.MODEL_LINESTYLES[name],
            label=plotting.MODEL_LABELS[name],
        )
        ax.fill_between(ks, q25, q75, color=color, alpha=0.15, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("cycle length $K$ (motifs)")
    ax.set_ylabel("NMSE (median, IQR)")
    ax.set_title("A: fixed 96-patch context (white)", fontsize=8)
    ax.legend(loc="lower left")

    ax = axes[1]
    cycles = controls["k1_cycles"]
    n_cycles = sorted({int(label.rsplit("_C", 1)[1]) for label in cycles})
    for kind in ("smooth", "walk", "white"):
        for name in ("timestral", "ciproto"):
            med = [cycles[f"{kind}_C{c}"][name]["nmse_median"] for c in n_cycles]
            ax.plot(
                n_cycles,
                med,
                color=plotting.MODEL_COLORS[name],
                linestyle=plotting.MODEL_LINESTYLES[name],
                marker="." if kind == "walk" else None,
                alpha={"smooth": 1.0, "walk": 0.6, "white": 0.35}[kind],
                label=f"{plotting.MODEL_LABELS[name]} {kind}",
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n_cycles)
    ax.set_xticklabels([str(c) for c in n_cycles])
    ax.set_xlabel("cycle count ($K = 1$)")
    ax.set_title("B: zero-IDF vs context length", fontsize=8)
    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    plotting.save_figure(fig, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sweep", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    parser.add_argument(
        "--forecasts", type=Path, default=HERE.parent / "outputs/forecasts.npz"
    )
    parser.add_argument(
        "--controls", type=Path, default=HERE.parent / "outputs/controls.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    sweep = json.loads(args.sweep.read_text())
    plotting.apply_style()
    dissociation_figure(sweep, args.output_dir / "dissociation.png")
    examples_figure(sweep, args.forecasts, args.output_dir / "examples.png")
    if args.controls.exists():
        controls_figure(
            json.loads(args.controls.read_text()), args.output_dir / "controls.png"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
