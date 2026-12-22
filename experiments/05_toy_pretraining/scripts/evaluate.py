"""Band-grid notch probe on Experiment 5 checkpoints.

Sweeps the canonical band grid on each trained checkpoint and plots NMSE vs
band per mixer; a surgical notch at the excluded copy band (e.g. b = 7 under
Arm-Notch7) with intact rotation bands is the H1 prediction for the
attention mixer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import data, model, plotting  # noqa: E402

MIXER_COLORS = {"attn": "#009E73", "ssm": "#0072B2", "alt": "#D55E00"}
NOTCHES = {"notch7": data.NOTCH7, "notch8": data.NOTCH8}


def band_errors(net, bands: np.ndarray) -> dict[str, dict]:
    out = {}
    for b in bands:
        x, y = data.pure_tone_contexts([b], data.phase_grid())
        with torch.no_grad():
            pred = net(torch.from_numpy(x)).select(1, -1).numpy()
        e = ((pred - y) ** 2).mean(axis=1) / (y**2).mean(axis=1)
        out[f"{b:g}"] = {
            "nmse_median": float(np.median(e)),
            "nmse_q25": float(np.percentile(e, 25)),
            "nmse_q75": float(np.percentile(e, 75)),
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=list(NOTCHES), required=True)
    parser.add_argument("--mixers", default="attn,ssm,alt")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "outputs")
    args = parser.parse_args(argv)

    bands = data.band_grid()
    result = {"bands": list(bands), "notch": NOTCHES[args.arm], "mixers": {}}
    for mixer in args.mixers.split(","):
        per_seed = []
        for seed in args.seeds.split(","):
            ckpt = args.output_dir / "ckpt" / f"{args.arm}_{mixer}_s{seed}.pt"
            net = model.build(mixer)
            net.load_state_dict(torch.load(ckpt, weights_only=True))
            net.eval()
            per_seed.append(band_errors(net, bands))
            print(f"evaluated {ckpt.name}", flush=True)
        result["mixers"][mixer] = {
            stat: {
                b: float(np.median([s[b][stat] for s in per_seed])) for b in per_seed[0]
            }
            for stat in ("nmse_median", "nmse_q25", "nmse_q75")
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"eval_{args.arm}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_path}")

    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(plotting.TEXT_WIDTH, 2.6))
    for mixer, errors in result["mixers"].items():
        med = [errors["nmse_median"][f"{b:g}"] for b in bands]
        q25 = [errors["nmse_q25"][f"{b:g}"] for b in bands]
        q75 = [errors["nmse_q75"][f"{b:g}"] for b in bands]
        ax.plot(bands, med, color=MIXER_COLORS[mixer], label=mixer)
        ax.fill_between(
            bands, q25, q75, color=MIXER_COLORS[mixer], alpha=0.15, linewidth=0
        )
    lo, hi = NOTCHES[args.arm]
    ax.axvspan(lo, hi, color=plotting.GRID, alpha=0.6, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("band $b$ (cycles per patch)")
    ax.set_ylabel("NMSE (median, IQR)")
    ax.set_title(
        f"arm {args.arm}: zero training power in $b \\in [{lo}, {hi}]$", fontsize=8
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    plotting.save_figure(fig, HERE.parent / "figs" / f"{args.arm}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
