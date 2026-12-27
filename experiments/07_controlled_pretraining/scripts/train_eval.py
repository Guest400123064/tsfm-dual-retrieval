"""Exp 07 v2: Parameter-matched 5-mixer x 4-notch controlled 2-layer pretraining."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from retrieval.data import PATCH, band_grid, phase_grid, pure_tone_contexts
from retrieval.io import read_json, write_json
from retrieval.toy import (
    MIXERS,
    NOTCH5,
    NOTCH7,
    NOTCH8,
    NOTCH11,
    ToyForecaster,
    sample_patch_normalized_motif_cycles,
    train_mixed,
)

ARMS = {
    "notch5": (5.0, [NOTCH5]),
    "notch7": (7.0, [NOTCH7]),
    "notch8": (8.0, [NOTCH8]),
    "notch11": (11.0, [NOTCH11]),
}
K_GRID = (1, 2, 3, 4, 5, 6, 7)
N_EVAL_MOTIFS = 64
N_PATCHES = 16


def _nmse_median(pred: torch.Tensor, target: torch.Tensor) -> float:
    per_row = ((pred - target) ** 2).mean(dim=1) / (target**2).mean(dim=1)
    return float(torch.median(per_row).item())


def _build_eval_probes(
    device: torch.device,
) -> tuple[
    np.ndarray,
    dict[str, tuple[torch.Tensor, torch.Tensor]],
    dict[int, tuple[torch.Tensor, torch.Tensor]],
]:
    bands = band_grid()
    phases = phase_grid(16)
    tone_probes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for b in bands:
        x, y = pure_tone_contexts(
            [float(b)], phases, context=N_PATCHES * PATCH, horizon=PATCH
        )
        tone_probes[f"{b:.2f}"] = (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
        )

    # Fixed L=16 patches (matching training length), per-patch normalized,
    # random cyclic phase offsets -> zero fixed-lag or cyc[0] shortcut.
    motif_probes: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    ctx_len = N_PATCHES * PATCH
    for k_period in K_GRID:
        rng_e = np.random.default_rng(70_000 + k_period)
        seq = sample_patch_normalized_motif_cycles(
            rng_e, N_EVAL_MOTIFS, [k_period], n_patches=N_PATCHES, patch=PATCH
        )
        motif_probes[k_period] = (
            torch.from_numpy(seq[:, :ctx_len].astype(np.float32)).to(device),
            torch.from_numpy(seq[:, ctx_len:].astype(np.float32)).to(device),
        )
    return bands, tone_probes, motif_probes


def _train_one(
    arm: str,
    mixer: str,
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
    tone_probes: dict[str, tuple[torch.Tensor, torch.Tensor]],
    motif_probes: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ckpt_dir: Path,
) -> dict:
    ckpt_path = ckpt_dir / f"v2_{arm}_{mixer}_s{seed}.json"
    if ckpt_path.exists():
        print(f"cached {ckpt_path.name}")
        return read_json(ckpt_path)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1000 * (list(ARMS).index(arm) + 1))

    model = ToyForecaster(mixer=mixer, hidden_size=128, num_heads=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    target_band, notches = ARMS[arm]
    wall = train_mixed(model, rng, steps, batch_size, N_PATCHES, notches, device)

    model.eval()
    tone_nmse: dict[str, float] = {}
    motif_nmse: dict[str, float] = {}
    with torch.no_grad():
        for b_key, (px, py) in tone_probes.items():
            yh = model(px)[:, -1, :]
            tone_nmse[b_key] = _nmse_median(yh, py)
        for k_period, (px, py) in motif_probes.items():
            yh = model(px)[:, -1, :]
            motif_nmse[f"K{k_period}"] = _nmse_median(yh, py)

    result = {
        "arm": arm,
        "mixer": mixer,
        "seed": seed,
        "n_params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "wall_s": round(wall, 1),
        "tone_nmse": tone_nmse,
        "motif_nmse": motif_nmse,
    }
    write_json(ckpt_path, result)
    tb_key = f"{target_band:.2f}"
    tr_key = f"{target_band + 0.25:.2f}"
    print(
        f"{arm:7s} {mixer:10s} s{seed} ({wall:5.1f}s) | "
        f"b{int(target_band)}={tone_nmse[tb_key]:.4f} "
        f"b{target_band + 0.25:.2f}={tone_nmse[tr_key]:.4f} | "
        f"K1={motif_nmse['K1']:.4f} K2={motif_nmse['K2']:.4f} "
        f"K5={motif_nmse['K5']:.4f} K7={motif_nmse['K7']:.4f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"training on device={device}, steps={args.steps}, "
        f"batch={args.batch}, seeds={args.seeds}"
    )
    _, tone_probes, motif_probes = _build_eval_probes(device)
    ckpt_dir = args.output.parent / "cells"

    runs = []
    for arm in ARMS:
        for mixer in MIXERS:
            for seed in args.seeds:
                runs.append(
                    _train_one(
                        arm,
                        mixer,
                        seed,
                        args.steps,
                        args.batch,
                        device,
                        tone_probes,
                        motif_probes,
                        ckpt_dir,
                    )
                )

    summary: dict[str, dict] = {}
    for arm in ARMS:
        summary[arm] = {}
        for mixer in MIXERS:
            sub = [r for r in runs if r["arm"] == arm and r["mixer"] == mixer]
            b_keys = list(sub[0]["tone_nmse"].keys())
            k_keys = list(sub[0]["motif_nmse"].keys())
            summary[arm][mixer] = {
                "n_params": sub[0]["n_params"],
                "tone_nmse": {
                    k: float(np.median([r["tone_nmse"][k] for r in sub]))
                    for k in b_keys
                },
                "tone_nmse_range": {
                    k: [
                        float(np.min([r["tone_nmse"][k] for r in sub])),
                        float(np.max([r["tone_nmse"][k] for r in sub])),
                    ]
                    for k in (
                        "5.00",
                        "5.25",
                        "7.00",
                        "7.25",
                        "8.00",
                        "8.25",
                        "11.00",
                        "11.25",
                    )
                },
                "motif_nmse": {
                    k: float(np.median([r["motif_nmse"][k] for r in sub]))
                    for k in k_keys
                },
                "motif_nmse_range": {
                    k: [
                        float(np.min([r["motif_nmse"][k] for r in sub])),
                        float(np.max([r["motif_nmse"][k] for r in sub])),
                    ]
                    for k in k_keys
                },
            }

    payload = {
        "design": {
            "device": str(device),
            "steps": args.steps,
            "batch_size": args.batch,
            "seeds": args.seeds,
            "mixers": list(MIXERS),
            "param_counts": {m: summary["notch7"][m]["n_params"] for m in MIXERS},
            "arms": {k: [list(iv) for iv in v[1]] for k, v in ARMS.items()},
            "hidden_size": 128,
            "num_layers": 2,
            "context_patches": N_PATCHES,
            "noise_std": 0.25,
            "p_motif": 0.35,
            "train_motif_ks": [2, 3, 4, 5, 6, 7],
            "eval_motif_ks": list(K_GRID),
            "eval_motif_context": (
                "fixed L=16 patches, per-patch normalized, random cyclic offset"
            ),
        },
        "summary": summary,
        "runs": runs,
    }
    write_json(args.output, payload)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
