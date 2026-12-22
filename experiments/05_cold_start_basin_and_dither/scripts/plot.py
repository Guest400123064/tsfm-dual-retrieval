"""Plot Experiment 05: cold-start basin, harmonic contagion, and carrier dither."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.plotting import (
    ACCENT,
    INK,
    MODEL_COLORS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)


def _plot_basin_and_contagion(data: dict, out_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.55), constrained_layout=True)

    # Panel A: Orthogonal subspace projection error (same metric across all bars)
    ax = axes[0]
    hc = data["harmonic_contagion"]
    groups = [
        ("0.7 b4\nalone", hc["0.7b4_alone"]["b1_err"]["median"], None),
        (
            "0.7 b4\n+0.3 b7",
            hc["0.7b4+0.3b7"]["b1_err"]["median"],
            hc["0.7b4+0.3b7"]["b2_err"]["median"],
        ),
        (
            "0.7 b4\n+0.3 b15",
            hc["0.7b4+0.3b15"]["b1_err"]["median"],
            hc["0.7b4+0.3b15"]["b2_err"]["median"],
        ),
        (
            "0.7 b4.25\n+0.3 b15",
            hc["0.7b4.25+0.3b15"]["b1_err"]["median"],
            hc["0.7b4.25+0.3b15"]["b2_err"]["median"],
        ),
    ]
    x_pos = np.arange(len(groups))
    w = 0.34
    b1_vals = [g[1] for g in groups]
    ax.bar(
        x_pos - w / 2,
        b1_vals,
        width=w,
        color=MODEL_COLORS["timestral"],
        label="primary (b4 / b4.25)",
    )
    b2_x = [i + w / 2 for i, g in enumerate(groups) if g[2] is not None]
    b2_vals = [g[2] for g in groups if g[2] is not None]
    ax.bar(b2_x, b2_vals, width=w, color=ACCENT, label="secondary (b7 / b15)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 5.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.5)
    ax.set_ylabel("Subspace projection NMSE")
    ax.set_title("A. Orthogonal harmonic contagion")
    ax.legend(loc="upper left", fontsize=6)

    # Panel B: Cold-start basin vs adjacent-patch RMS divergence
    ax = axes[1]
    bw = data["basin_width"]
    amps = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    styles = [
        ("iid", "iid (vs repK1)", MODEL_COLORS["timestral"], "-", "o", "pred_vs_rep1"),
        (
            "slow_b037",
            "b=0.37 (sub)",
            "#0072B2",
            "--",
            "s",
            "rep1_after_sub",
        ),
        ("linear_ramp", "ramp (sub)", ACCENT, "-.", "^", "rep1_after_sub"),
        ("slow_b002", "b=0.02 (sub)", MUTED, ":", "d", "rep1_after_sub"),
    ]
    for key, label, color, ls, mk, metric in styles:
        xs = [bw[key][f"{a:.2f}"]["adj_patch_diff"] for a in amps]
        ys = [bw[key][f"{a:.2f}"][metric]["median"] for a in amps]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=mk, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 2.5)
    ax.set_xlabel("Adjacent-patch RMS diff / std")
    ax.set_ylabel("repK1 recovery NMSE")
    ax.set_title("B. Cold-start basin collapse")
    ax.legend(loc="lower left", fontsize=5.8)

    # Panel C: Context-length sweep for repK1 + 0.20*slow(b=0.37)
    ax = axes[2]
    ls_data = data["slow037_length_sweep"]
    ls = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16]
    meds = [ls_data[f"L{n}"]["rep1_after_sub"]["median"] for n in ls]
    q25s = [ls_data[f"L{n}"]["rep1_after_sub"]["q25"] for n in ls]
    q75s = [ls_data[f"L{n}"]["rep1_after_sub"]["q75"] for n in ls]
    ax.fill_between(ls, q25s, q75s, color=MODEL_COLORS["timestral"], alpha=0.18)
    ax.plot(ls, meds, color=MODEL_COLORS["timestral"], marker="o")
    ax.axvline(9, color=MUTED, linestyle="--", linewidth=0.9)
    ax.text(9.3, 0.22, "$\\Delta L=8$\nanchor", fontsize=6.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 1.0)
    ax.set_xlabel("Context length $L$ (patches)")
    ax.set_ylabel("repK1 recovery NMSE")
    ax.set_title("C. b=0.37 length sweep")

    save_figure(fig, out_path)


def _plot_carrier_dither(data: dict, out_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), constrained_layout=True)

    # Panel A: DC (+1/-1) carrier across eps/std on 5 signals
    ax = axes[0]
    dc = data["carrier_dither"]["dc"]
    eps_vals = [0.0, 0.05, 0.10, 0.15, 0.30]
    series = [
        ("repK1_white", "repK1 white", ACCENT, "-", "o"),
        ("b15", "b=15 (Nyquist copy)", "#CC79A7", "--", "s"),
        ("b7", "b=7 (copy)", "#0072B2", "-.", "^"),
        ("0.7b4+0.3b15", "0.7 b4 + 0.3 b15", MODEL_COLORS["timestral"], "-", "d"),
        ("b4.25_healthy", "b=4.25 (healthy)", INK, ":", "x"),
    ]
    for key, label, color, ls, mk in series:
        ys = [dc[key][f"{e:.2f}"]["median"] for e in eps_vals]
        ax.plot(eps_vals, ys, color=color, linestyle=ls, marker=mk, label=label)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 2.5)
    ax.set_xlabel("Carrier amplitude $\\varepsilon / \\mathrm{std}(x)$")
    ax.set_ylabel("Recovered NMSE (median)")
    ax.set_title("A. Reversible DC (+1/−1) carrier dithering")
    ax.legend(loc="upper right", fontsize=6.0)

    # Panel B: Carrier geometry & subtraction ablations at eps=0.30
    ax = axes[1]
    cd = data["carrier_dither"]
    ab = data["dither_ablations"]
    groups = [
        ("repK1", "repK1_white"),
        ("b=15", "b15"),
        ("0.7b4+0.3b15", "0.7b4+0.3b15"),
        ("b=4.25", "b4.25_healthy"),
    ]
    x_pos = np.arange(len(groups))
    w = 0.18
    bars = [
        (
            "DC recovered",
            MODEL_COLORS["timestral"],
            lambda s: ab[s]["0.30"]["recovered"]["median"],
        ),
        ("DC no-sub", "#E69F00", lambda s: ab[s]["0.30"]["no_subtract"]["median"]),
        ("DC wrong-sign", ACCENT, lambda s: ab[s]["0.30"]["wrong_sign"]["median"]),
        ("rand (per-row)", "#0072B2", lambda s: cd["rand"][s]["0.30"]["median"]),
    ]
    for idx, (label, color, fn) in enumerate(bars):
        vals = [fn(sig) for _, sig in groups]
        ax.bar(x_pos + (idx - 1.5) * w, vals, width=w, color=color, label=label)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.5)
    ax.set_ylabel("NMSE at $\\varepsilon/\\mathrm{std}=0.30$")
    ax.set_title("B. Carrier ablations & geometry")
    ax.legend(loc="upper right", fontsize=5.8, ncol=2)

    save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    _plot_basin_and_contagion(data, args.output_dir / "basin_and_contagion.png")
    _plot_carrier_dither(data, args.output_dir / "carrier_dither.png")


if __name__ == "__main__":
    main()
