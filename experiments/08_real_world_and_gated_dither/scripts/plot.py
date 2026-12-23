"""Plot Experiment 08: real ECG alignment, denoising, gating, and prefix anchor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from retrieval.plotting import (
    ACCENT,
    INK,
    MODEL_COLORS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)


def _plot_real_world(data: dict, out_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.65), constrained_layout=True)

    # Panel A: Beat-aligned real MIT-BIH ECG across s=28..36 (canonical beat boundary 0)
    ax = axes[0]
    ea = data["ecg_beat_alignment"]
    xs = [28, 30, 32, 34, 36]
    ax.plot(
        xs,
        [ea[f"s{s}"]["timestral"]["bare_nmse"]["median"] for s in xs],
        color=MODEL_COLORS["timestral"],
        marker="o",
        label="Timestral bare",
    )
    ax.plot(
        xs,
        [ea[f"s{s}"]["timestral"]["prefix_nmse"]["median"] for s in xs],
        color=MODEL_COLORS["timestral"],
        linestyle="--",
        marker="o",
        markersize=3,
        label="Timestral + [-p1]",
    )
    ax.plot(
        xs,
        [ea[f"s{s}"]["timesfm3"]["bare_nmse"]["median"] for s in xs],
        color=ACCENT,
        marker="s",
        label="TimesFM 3.0 bare",
    )
    ax.plot(
        xs,
        [ea[f"s{s}"]["timesfm3"]["gated_nmse"]["median"] for s in xs],
        color=MODEL_COLORS["ciproto"],
        linestyle=":",
        marker="^",
        markersize=3.5,
        label="TimesFM 3.0 + dither",
    )
    ax.plot(
        xs,
        [ea[f"s{s}"]["timesfm3"]["prefix_nmse"]["median"] for s in xs],
        color=INK,
        linestyle="--",
        marker="s",
        markersize=3,
        label="TimesFM 3.0 + [-p1]",
    )
    ax.set_yscale("log")
    ax.set_ylim(8e-3, 12.0)
    ax.set_xticks(xs)
    ax.set_xlabel("Samples per heartbeat $s$")
    ax.set_ylabel("Median NMSE (MIT-BIH ECG)")
    ax.set_title("A. Real ECG $s=32$ backfire")
    ax.legend(loc="upper left", fontsize=4.8)

    # Panel B: Both denoising arms (pulse_comb_s32 + ecg_beat_s32)
    ax = axes[1]
    dn_p = data["denoising_backfire"]["pulse_comb_s32"]
    dn_e = data["denoising_backfire"]["ecg_beat_s32"]
    sigmas = [0.50, 0.30, 0.15, 0.05, 0.00]
    x_idx = list(range(len(sigmas)))
    ax.plot(
        x_idx,
        [
            dn_p[f"sigma_{s:.2f}"]["timestral"]["bare_vs_clean"]["median"]
            for s in sigmas
        ],
        color=MODEL_COLORS["timestral"],
        marker="o",
        label="pulse: Timestral bare",
    )
    ax.plot(
        x_idx,
        [
            dn_p[f"sigma_{s:.2f}"]["timestral"]["gated_t985_vs_clean"]["median"]
            for s in sigmas
        ],
        color=MODEL_COLORS["timestral"],
        linestyle="--",
        marker="o",
        markersize=3,
        label="pulse: Timestral g(.985)",
    )
    ax.plot(
        x_idx,
        [
            dn_e[f"sigma_{s:.2f}"]["timestral"]["bare_vs_clean"]["median"]
            for s in sigmas
        ],
        color=INK,
        linestyle=":",
        marker="x",
        label="ECG: Timestral bare",
    )
    ax.plot(
        x_idx,
        [dn_e[f"sigma_{s:.2f}"]["timesfm3"]["bare_vs_clean"]["median"] for s in sigmas],
        color=ACCENT,
        marker="s",
        label="ECG: TimesFM 3.0 bare",
    )
    ax.plot(
        x_idx,
        [
            dn_e[f"sigma_{s:.2f}"]["timesfm3"]["gated_vs_clean"]["median"]
            for s in sigmas
        ],
        color=MODEL_COLORS["ciproto"],
        linestyle="--",
        marker="s",
        markersize=3,
        label="ECG: TimesFM 3.0 gated",
    )
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 5.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{s:.2f}" for s in sigmas], fontsize=6.5)
    ax.set_xlabel("Input noise $\\sigma$ (denoising $\\rightarrow$)")
    ax.set_ylabel("NMSE vs clean target")
    ax.set_title("B. Denoising sweep (pulse & ECG)")
    ax.legend(loc="lower left", fontsize=4.8)

    # Panel C: Multi-patch horizon H=32..128
    ax = axes[2]
    mh_r = data["multi_horizon"]["repK1_white"]
    mh_e = data["multi_horizon"]["ecg_beat_s32"]
    hs = [32, 64, 96, 128]
    ax.plot(
        hs,
        [mh_e[f"H{h}"]["timesfm3"]["bare"]["median"] for h in hs],
        color=ACCENT,
        linestyle=":",
        marker="s",
        label="ECG TimesFM3 bare",
    )
    ax.plot(
        hs,
        [mh_e[f"H{h}"]["timesfm3"]["gated"]["median"] for h in hs],
        color=ACCENT,
        linestyle="--",
        marker="^",
        label="ECG TimesFM3 dither",
    )
    ax.plot(
        hs,
        [mh_e[f"H{h}"]["timesfm3"]["prefix"]["median"] for h in hs],
        color=INK,
        marker="s",
        label="ECG TimesFM3 [-p1]",
    )
    ax.plot(
        hs,
        [mh_r[f"H{h}"]["timestral"]["bare"]["median"] for h in hs],
        color=MUTED,
        linestyle=":",
        marker="o",
        label="repK1 Timestral bare",
    )
    ax.plot(
        hs,
        [mh_r[f"H{h}"]["timestral"]["prefix"]["median"] for h in hs],
        color=MODEL_COLORS["timestral"],
        marker="o",
        label="repK1 Timestral [-p1]",
    )
    ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 3.5)
    ax.set_xticks(hs)
    ax.set_xlabel("Forecast horizon $H$ (samples)")
    ax.set_ylabel("Median NMSE")
    ax.set_title("C. Multi-patch $H=32$–$128$")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.69), fontsize=4.8)

    save_figure(fig, out_path)


def _plot_prefix_vs_dither(data: dict, out_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.55), constrained_layout=True)

    pd = data["prefix_dilution"]
    ls = [4, 8, 16, 32, 64, 128]

    for ax, sname, title in (
        (axes[0], "repK1_white", "A. 1-patch prefix dilution (repK1 white)"),
        (axes[1], "b15", "B. 1-patch prefix dilution (Nyquist b=15)"),
    ):
        ax.plot(
            ls,
            [pd["timestral"][sname][f"L{n}"]["bare"]["median"] for n in ls],
            color=MUTED,
            linestyle=":",
            marker="o",
            label="Timestral bare",
        )
        ax.plot(
            ls,
            [pd["timestral"][sname][f"L{n}"]["neg_first"]["median"] for n in ls],
            color=MODEL_COLORS["timestral"],
            marker="o",
            label="Timestral + [-p1]",
        )
        ax.plot(
            ls,
            [pd["timesfm3"][sname][f"L{n}"]["bare"]["median"] for n in ls],
            color=ACCENT,
            linestyle=":",
            marker="s",
            label="TimesFM 3.0 bare",
        )
        ax.plot(
            ls,
            [pd["timesfm3"][sname][f"L{n}"]["zero"]["median"] for n in ls],
            color="#CC79A7",
            linestyle="--",
            marker="^",
            label="TimesFM 3.0 + [zero]",
        )
        ax.plot(
            ls,
            [pd["timesfm3"][sname][f"L{n}"]["neg_first"]["median"] for n in ls],
            color=MODEL_COLORS["ciproto"],
            marker="s",
            label="TimesFM 3.0 + 1×[-p1]",
        )
        prop_ys = [
            pd["timesfm3"][sname][f"L{n}"].get(
                "neg_ratio_32", pd["timesfm3"][sname][f"L{n}"]["neg_first"]
            )["median"]
            for n in ls
        ]
        ax.plot(
            ls,
            prop_ys,
            color=INK,
            linestyle="-.",
            marker="d",
            markersize=3.5,
            label="TimesFM 3.0 + (L/32)×[-p1]",
        )
        placebo_ys = [
            pd["timesfm3"][sname][f"L{n}"].get(
                "position_placebo_32",
                pd["timesfm3"][sname][f"L{n}"]["neg_first"],
            )["median"]
            for n in ls
        ]
        ax.plot(
            ls,
            placebo_ys,
            color=MUTED,
            linestyle="--",
            marker="x",
            label="TimesFM 3.0 + positional placebo",
        )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ls)
        ax.set_xticklabels([str(n) for n in ls])
        ax.set_ylim(1.5e-3, 4.0)
        ax.set_xlabel("Context length $L$ (patches)")
        ax.set_ylabel("Median NMSE")
        ax.set_title(title)
        if sname == "repK1_white":
            ax.legend(loc="center", bbox_to_anchor=(0.62, 0.56), fontsize=5.5)

    save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    _plot_real_world(data, args.output_dir / "real_world_and_gating.png")
    _plot_prefix_vs_dither(data, args.output_dir / "prefix_vs_dither.png")


if __name__ == "__main__":
    main()
