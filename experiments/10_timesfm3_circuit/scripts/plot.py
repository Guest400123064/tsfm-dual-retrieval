"""Plot Exp 10 attention/causal separation and prefix intervention results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from retrieval.io import read_json
from retrieval.plotting import (
    ACCENT,
    INK,
    MODEL_COLORS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=Path("outputs/sweep.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("figs/circuit_evidence.png")
    )
    args = parser.parse_args(argv)
    data = read_json(args.input)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.5))
    top = {tuple(head) for head in data["selected"]["top"]}
    induction = {tuple(head) for head in data["selected"]["induction_attention"]}

    ax = axes[0, 0]
    successor = {
        (row["layer"], row["head"]): row["score"]
        for row in data["attention"]["forecast_successor"]
    }
    for row in data["screen"]:
        head = (row["layer"], row["head"])
        selected = head in top
        ax.scatter(
            successor[head],
            row["copy_effect"],
            s=24 if selected else 8,
            color=ACCENT if selected else MUTED,
            alpha=0.9 if selected else 0.45,
            zorder=3 if selected else 2,
        )
    for head in induction:
        ax.scatter(
            successor[head],
            next(
                row["copy_effect"]
                for row in data["screen"]
                if (row["layer"], row["head"]) == head
            ),
            s=55,
            facecolors="none",
            edgecolors=MODEL_COLORS["ciproto"],
            linewidths=1.0,
        )
    ax.scatter([], [], s=24, color=ACCENT, label="causal-copy set")
    ax.scatter(
        [],
        [],
        s=55,
        facecolors="none",
        edgecolors=MODEL_COLORS["ciproto"],
        label="successor-attention set",
    )
    ax.legend()
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set(xlabel="Forecast-query successor attention", ylabel="Ablation copy effect")
    ax.set_title("A  Attention is not causal effect", loc="left")

    ax = axes[0, 1]
    clean = data["heldout_cycle"]["clean"]
    ablation = data["heldout_cycle"]["ablation"]
    sizes = sorted({1, 2, 4, len(top)})
    for arm, linestyle in (("base", "-"), ("swap", "--")):
        values = [clean[arm]["median"]] + [
            ablation[f"top{size}"][arm]["median"] for size in sizes
        ]
        ax.plot(
            [0, *sizes],
            values,
            marker="o",
            linestyle=linestyle,
            color=MODEL_COLORS["timesfm3"],
            label=f"top heads: {arm}",
        )
        control = ablation["controls"][arm]["median"]
        ax.scatter(
            [len(top)], [control], marker="x", s=45, color=INK, label=f"controls: {arm}"
        )
        ax.scatter(
            [len(top)],
            [ablation["induction"][arm]["median"]],
            marker="^",
            s=40,
            color=MODEL_COLORS["ciproto"],
            label=f"successor set: {arm}",
        )
    ax.set(xlabel="Number of ablated heads", ylabel="Held-out NMSE", xticks=[0, *sizes])
    ax.set_title("B  Held-out cumulative ablation", loc="left")
    ax.legend(ncol=2)

    ax = axes[1, 0]
    rescue = data["repk1_rescue"]
    labels = ["bare", "anti-\nphase", "zero", "− L18H0", "− L1H7", "− controls"]
    values = [
        rescue["clean"]["bare"]["median"],
        rescue["clean"]["neg_first"]["median"],
        rescue["clean"]["zero"]["median"],
        rescue["key_heads"]["previous_readout"]["ablation"]["median"],
        rescue["key_heads"]["successor"]["ablation"]["median"],
        rescue["ablation"]["controls"]["median"],
    ]
    colors = [
        MUTED,
        MODEL_COLORS["timesfm3"],
        MUTED,
        ACCENT,
        MODEL_COLORS["ciproto"],
        INK,
    ]
    bars = ax.bar(np.arange(len(values)), values, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(labels)), labels=labels)
    ax.set(ylabel="repK1 NMSE (log scale)")
    ax.set_title("C  Prefix rescue and head necessity", loc="left")

    ax = axes[1, 1]
    patch = rescue["patching"]
    labels = ["prefix → bare", "bare → prefix"]
    x = np.arange(2)
    width = 0.25
    top_values = [
        rescue["key_heads"]["previous_readout"]["patching"]["neg_first_to_bare"][
            "median"
        ],
        rescue["key_heads"]["previous_readout"]["patching"]["bare_to_neg_first"][
            "median"
        ],
    ]
    induction_values = [
        rescue["key_heads"]["successor"]["patching"]["neg_first_to_bare"]["median"],
        rescue["key_heads"]["successor"]["patching"]["bare_to_neg_first"]["median"],
    ]
    control_values = [
        patch["controls_neg_first_to_bare"]["median"],
        patch["controls_bare_to_neg_first"]["median"],
    ]
    ax.bar(x - width, top_values, width, color=ACCENT, label="L18H0 previous readout")
    ax.bar(
        x,
        induction_values,
        width,
        color=MODEL_COLORS["ciproto"],
        label="L1H7 successor",
    )
    ax.bar(x + width, control_values, width, color=MUTED, label="control heads")
    ax.set_yscale("log")
    ax.set_ylim(top=20)
    ax.set_xticks(x, labels=labels)
    ax.set(ylabel="Patched repK1 NMSE (log scale)")
    ax.set_title("D  Cross-condition activation patching", loc="left")
    ax.legend()

    fig.tight_layout()
    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
