"""Plot Experiment 08: real ECG alignment, both denoising arms, and multi-horizon."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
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
        [ea[f"s{s}"]["timestral"]["gated_nmse"]["median"] for s in xs],
        color=MODEL_COLORS["timestral"],
        linestyle="--",
        marker="o",
        markersize=3,
        label="Timestral + gated DC",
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
        linestyle="--",
        marker="s",
        markersize=3,
        label="TimesFM 3.0 + gated rand",
    )
    ax.set_yscale("log")
    ax.set_ylim(8e-3, 7.0)
    ax.set_xticks(xs)
    ax.set_xlabel("Samples per heartbeat $s$")
    ax.set_ylabel("Median NMSE (MIT-BIH ECG)")
    ax.set_title("A. Real ECG $s=32$ backfire")
    ax.legend(loc="upper left", fontsize=5.1)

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

    # Panel C: Multi-patch horizon H=32..128 (all 4 model x signal arms)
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
        marker="s",
        label="ECG TimesFM3 gated",
    )
    ax.plot(
        hs,
        [mh_r[f"H{h}"]["timesfm3"]["gated"]["median"] for h in hs],
        color=MODEL_COLORS["ciproto"],
        linestyle="--",
        marker="^",
        label="repK1 TimesFM3 gated",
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
        [mh_r[f"H{h}"]["timestral"]["gated"]["median"] for h in hs],
        color=MODEL_COLORS["timestral"],
        marker="o",
        label="repK1 Timestral gated",
    )
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 3.5)
    ax.set_xticks(hs)
    ax.set_xlabel("Forecast horizon $H$ (samples)")
    ax.set_ylabel("Median NMSE")
    ax.set_title("C. Multi-patch $H=32$–$128$")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=4.8)

    save_figure(fig, args.output)


if __name__ == "__main__":
    main()
