"""Exp 07: Controlled 2-layer pretraining across 4 mixers and 2 spectral notches."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from retrieval.data import PATCH, band_grid, phase_grid, pure_tone_contexts
from retrieval.motifs import motif
from retrieval.toy import MIXERS, NOTCH7, NOTCH8, ToyForecaster, sample_mixed_batch

ARMS = {
    "notch7": [NOTCH7],
    "notch8": [NOTCH8],
}
K_GRID = (1, 2, 4, 8, 16)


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
        x, y = pure_tone_contexts([float(b)], phases, context=512, horizon=PATCH)
        tone_probes[f"{b:.2f}"] = (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
        )

    motif_probes: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for k_period in K_GRID:
        xs, ys = [], []
        n_ctx = max(16, 3 * k_period)
        reps = (n_ctx + 1 + k_period - 1) // k_period
        for seed in range(32):
            rng = np.random.default_rng(50_000 * k_period + seed)
            cyc = np.concatenate([motif("white", rng, PATCH) for _ in range(k_period)])
            full = np.tile(cyc, reps)
            ctx = n_ctx * PATCH
            xs.append(full[:ctx])
            ys.append(full[ctx : ctx + PATCH])
        motif_probes[k_period] = (
            torch.from_numpy(np.stack(xs).astype(np.float32)).to(device),
            torch.from_numpy(np.stack(ys).astype(np.float32)).to(device),
        )
    return bands, tone_probes, motif_probes


def _train_one(
    arm: str,
    mixer: str,
    seed: int,
    steps: int,
    device: torch.device,
    tone_probes: dict[str, tuple[torch.Tensor, torch.Tensor]],
    motif_probes: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ckpt_dir: Path,
) -> dict:
    ckpt_path = ckpt_dir / f"{arm}_{mixer}_s{seed}.json"
    if ckpt_path.exists():
        print(f"cached {ckpt_path.name}")
        return json.loads(ckpt_path.read_text())

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1000 * (list(ARMS).index(arm) + 1))

    model = ToyForecaster(mixer=mixer, hidden_size=128, num_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    notches = ARMS[arm]
    t0 = time.time()
    for _step in range(1, steps + 1):
        xb, yb = sample_mixed_batch(
            rng,
            batch_size=64,
            n_patches=16,
            notches=notches,
            noise_std=0.25,
            p_motif=0.35,
            motif_ks=(2, 4, 8),
        )
        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).view(64, 16, PATCH).to(device)
        pred = model(xt)
        loss = F.mse_loss(pred, yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    wall = time.time() - t0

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
        "steps": steps,
        "wall_s": round(wall, 1),
        "tone_nmse": tone_nmse,
        "motif_nmse": motif_nmse,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{arm:6s} {mixer:8s} s{seed} ({wall:5.1f}s) | "
        f"b7={tone_nmse['7.00']:.4f} b7.25={tone_nmse['7.25']:.4f} "
        f"b8={tone_nmse['8.00']:.4f} b8.25={tone_nmse['8.25']:.4f} | "
        f"K1={motif_nmse['K1']:.4f} K2={motif_nmse['K2']:.4f} "
        f"K8={motif_nmse['K8']:.4f} K16={motif_nmse['K16']:.4f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on device={device}, steps={args.steps}, seeds={args.seeds}")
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
                        device,
                        tone_probes,
                        motif_probes,
                        ckpt_dir,
                    )
                )

    # Aggregate median across seeds per (arm, mixer)
    summary: dict[str, dict] = {}
    for arm in ARMS:
        summary[arm] = {}
        for mixer in MIXERS:
            sub = [r for r in runs if r["arm"] == arm and r["mixer"] == mixer]
            b_keys = list(sub[0]["tone_nmse"].keys())
            k_keys = list(sub[0]["motif_nmse"].keys())
            summary[arm][mixer] = {
                "tone_nmse": {
                    k: float(np.median([r["tone_nmse"][k] for r in sub]))
                    for k in b_keys
                },
                "motif_nmse": {
                    k: float(np.median([r["motif_nmse"][k] for r in sub]))
                    for k in k_keys
                },
            }

    payload = {
        "design": {
            "device": str(device),
            "steps": args.steps,
            "seeds": args.seeds,
            "mixers": list(MIXERS),
            "arms": {k: [list(iv) for iv in v] for k, v in ARMS.items()},
            "hidden_size": 128,
            "num_layers": 2,
            "noise_std": 0.25,
            "p_motif": 0.35,
        },
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
