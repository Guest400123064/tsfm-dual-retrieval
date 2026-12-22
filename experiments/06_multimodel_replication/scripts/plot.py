"""Plot Experiment 06: 4-model dissociation/cliff and TimesFM 3.0 basin/dither."""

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
    MODEL_LABELS,
    MODEL_LINESTYLES,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

ROOT = Path(__file__).resolve().parents[2]


def _plot_multimodel_dissociation(data: dict, out_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.55), constrained_layout=True)

    exp02_prev = json.loads(
        (ROOT / "02_double_dissociation/outputs/sweep.json").read_text()
    )
    exp03_prev = json.loads(
        (ROOT / "03_recall_cliff/outputs/motif_sweep.json").read_text()
    )

    # Panel A: 4-model white OOV motif dissociation (K=1..32)
    ax = axes[0]
    ks = [1, 2, 4, 8, 16, 32]
    for mname, marker in (
        ("timestral", "o"),
        ("timesfm3", "s"),
        ("chronos2", "^"),
        ("ciproto", "d"),
    ):
        if mname in ("timestral", "ciproto"):
            ys = [
                exp02_prev["constructions"]["white"][f"K{k}"][mname]["nmse_median"]
                for k in ks
            ]
        else:
            ys = [data["exp02_motifs"][mname]["white"][f"K{k}"]["median"] for k in ks]
        ax.plot(
            ks,
            ys,
            color=MODEL_COLORS[mname],
            linestyle=MODEL_LINESTYLES[mname],
            marker=marker,
            label=MODEL_LABELS[mname],
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(1e-3, 2.5)
    ax.set_xlabel("Cycle period $K$ (patches)")
    ax.set_ylabel("Median NMSE (white motifs)")
    ax.set_title("A. 4-model dissociation")
    ax.legend(loc="center right", fontsize=5.6)

    # Panel B: 4-model M=8 recall cliff (L = 6..12)
    ax = axes[1]
    ls = [6, 7, 8, 9, 10, 12]
    for mname, marker in (
        ("timestral", "o"),
        ("timesfm3", "s"),
        ("chronos2", "^"),
        ("ciproto", "d"),
    ):
        if mname in ("timestral", "ciproto"):
            ys = [exp03_prev["m"]["M8"][f"L{n}"][mname]["nmse_median"] for n in ls]
        else:
            ys = [
                data["exp03_cliff_and_tone"]["motif_cliff"][mname]["M8"][f"L{n}"][
                    "median"
                ]
                for n in ls
            ]
        ax.plot(
            ls,
            ys,
            color=MODEL_COLORS[mname],
            linestyle=MODEL_LINESTYLES[mname],
            marker=marker,
            label=MODEL_LABELS[mname],
        )
    ax.axvline(8.5, color=MUTED, linestyle="--", linewidth=0.9)
    ax.text(8.65, 0.25, "$L=M+1$", fontsize=6.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 2.0)
    ax.set_xticks(ls)
    ax.set_xlabel("Context length $L$ ($M=8$)")
    ax.set_ylabel("Median NMSE")
    ax.set_title("B. Exact $L=M+1$ 1-gram cliff")

    # Panel C: TimesFM 3.0 exact Prop. 1 masking (copy vs rotation)
    ax = axes[2]
    s = data["exp01_timesfm3"]["summary"]
    conds = ["L16", "L1", "diag"]
    x_pos = np.arange(len(conds))
    w = 0.34
    copy_vals = [s["copy_median_nmse"][c] for c in conds]
    rot_vals = [s["rotation_median_nmse"][c] for c in conds]
    ax.bar(x_pos - w / 2, copy_vals, width=w, color=ACCENT, label="copy (15 int)")
    ax.bar(
        x_pos + w / 2,
        rot_vals,
        width=w,
        color=MODEL_COLORS["ciproto"],
        label="rotation (45 frac)",
    )
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 4.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Median NMSE (TimesFM 3.0)")
    ax.set_title("C. Prop. 1 ($R^2 = 1.000$)")
    ax.legend(loc="lower right", fontsize=6)

    save_figure(fig, out_path)


def _plot_timesfm3_basin_dither(data: dict, out_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.55), constrained_layout=True)

    exp05_tim = json.loads(
        (ROOT / "05_cold_start_basin_and_dither/outputs/sweep.json").read_text()
    )
    e5 = data["exp05_timesfm3"]

    # Panel A: Orthogonal harmonic contagion on TimesFM 3.0
    ax = axes[0]
    hc = e5["harmonic_contagion"]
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
    ax.bar(
        x_pos - w / 2,
        [g[1] for g in groups],
        width=w,
        color=MODEL_COLORS["timesfm3"],
        label="primary (b4 / b4.25)",
    )
    b2_x = [i + w / 2 for i, g in enumerate(groups) if g[2] is not None]
    b2_vals = [g[2] for g in groups if g[2] is not None]
    ax.bar(b2_x, b2_vals, width=w, color=INK, label="secondary (b7 / b15)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 8.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.2)
    ax.set_ylabel("Subspace projection NMSE")
    ax.set_title("A. TimesFM 3.0 contagion")
    ax.legend(loc="upper left", fontsize=5.8)

    # Panel B: Basin width comparison (Timestral vs TimesFM 3.0)
    ax = axes[1]
    t_amps = [0.02, 0.05, 0.10, 0.20, 0.50]
    f_amps = [0.10, 0.20, 0.50, 0.80, 1.00, 1.50]
    ax.plot(
        t_amps,
        [
            exp05_tim["basin_width"]["iid"][f"{a:.2f}"]["pred_vs_rep1"]["median"]
            for a in t_amps
        ],
        color=MODEL_COLORS["timestral"],
        marker="o",
        label="Timestral (iid)",
    )
    ax.plot(
        t_amps,
        [
            exp05_tim["basin_width"]["slow_b037"][f"{a:.2f}"]["rep1_after_sub"][
                "median"
            ]
            for a in t_amps
        ],
        color=MODEL_COLORS["timestral"],
        linestyle="--",
        marker="o",
        markersize=3,
        label="Timestral (b=0.37)",
    )
    ax.plot(
        f_amps,
        [
            e5["basin_width"]["iid"][f"{a:.2f}"]["pred_vs_rep1"]["median"]
            for a in f_amps
        ],
        color=MODEL_COLORS["timesfm3"],
        marker="s",
        label="TimesFM 3.0 (iid)",
    )
    ax.plot(
        f_amps,
        [
            e5["basin_width"]["slow_b037"][f"{a:.2f}"]["rep1_after_sub"]["median"]
            for a in f_amps
        ],
        color=MODEL_COLORS["timesfm3"],
        linestyle="--",
        marker="s",
        markersize=3,
        label="TimesFM 3.0 (b=0.37)",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 3.0)
    ax.set_xlabel("Perturbation amplitude $a$")
    ax.set_ylabel("repK1 recovery NMSE")
    ax.set_title("B. 5–10× wider basin")
    ax.legend(loc="lower left", fontsize=5.4)

    # Panel C: TimesFM 3.0 parity-carrier dithering (per-row rand)
    ax = axes[2]
    rd = e5["carrier_dither"]["rand"]
    eps_vals = [0.0, 0.5, 0.8, 1.0, 1.5]
    series = [
        ("repK1_white", "repK1 white", ACCENT, "-", "o"),
        ("b15", "b=15 (Nyquist)", "#CC79A7", "--", "s"),
        ("b7", "b=7 (copy)", "#0072B2", "-.", "^"),
        ("0.7b4+0.3b15", "0.7 b4 + 0.3 b15", MODEL_COLORS["timestral"], "-", "d"),
        ("b4.25_healthy", "b=4.25 (healthy)", INK, ":", "x"),
    ]
    for key, label, color, ls, mk in series:
        ys = [rd[key][f"{e:.2f}"]["median"] for e in eps_vals]
        ax.plot(eps_vals, ys, color=color, linestyle=ls, marker=mk, label=label)
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 4.0)
    ax.set_xlabel("Parity carrier $\\varepsilon / \\mathrm{std}(x)$ (rand)")
    ax.set_ylabel("Recovered NMSE (median)")
    ax.set_title("C. TimesFM 3.0 dither")
    ax.legend(loc="upper right", fontsize=5.6)

    save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    _plot_multimodel_dissociation(data, args.output_dir / "multimodel_dissociation.png")
    _plot_timesfm3_basin_dither(data, args.output_dir / "timesfm3_basin_dither.png")


if __name__ == "__main__":
    main()
