"""Exp 08 P0.3: paired RoPE/NoPE prefix-count and positional-placebo controls."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from retrieval.data import PATCH, phase_grid, pure_tone_contexts
from retrieval.dither import prefix_anchor_forecast
from retrieval.toy import (
    NOTCH7,
    ToyForecaster,
    sample_mixed_batch,
    sample_patch_normalized_motif_cycles,
)

MIXERS = ("rope", "nope")
LENGTHS = (16, 32, 64, 128)
ARMS = ("bare", "single", "ratio_32", "position_placebo_32")
N_TRAIN_PATCHES = 16
N_EVAL_MOTIFS = 64


def _nmse_median(pred: np.ndarray, target: np.ndarray) -> float:
    per_row = np.mean((pred - target) ** 2, axis=1) / np.maximum(
        np.mean(target**2, axis=1), 1e-12
    )
    return float(np.median(per_row))


def _predict(model: ToyForecaster, device: torch.device, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        pred = model(torch.from_numpy(x).to(device))[:, -1, :]
    return pred.cpu().numpy()


def _evaluate(
    model: ToyForecaster, device: torch.device
) -> dict[str, dict[str, dict[str, float]]]:
    model.eval()
    output: dict[str, dict[str, dict[str, float]]] = {}
    for signal in ("repK1_white", "b7"):
        output[signal] = {}
        for n_patches in LENGTHS:
            context = n_patches * PATCH
            if signal == "repK1_white":
                rng = np.random.default_rng(90_000 + n_patches)
                seq = sample_patch_normalized_motif_cycles(
                    rng,
                    N_EVAL_MOTIFS,
                    [1],
                    n_patches=n_patches,
                    patch=PATCH,
                )
                x = seq[:, :context].astype(np.float32)
                y = seq[:, context:].astype(np.float32)
            else:
                x, y = pure_tone_contexts(
                    [7.0],
                    phase_grid(16),
                    context=context,
                    horizon=PATCH,
                )

            def predict(a: np.ndarray) -> np.ndarray:
                return _predict(model, device, a)

            preds = {
                "bare": predict(x),
                "single": prefix_anchor_forecast(predict, x),
                "ratio_32": prefix_anchor_forecast(predict, x, ratio=1 / 32),
                "position_placebo_32": prefix_anchor_forecast(
                    predict, x, kind="position_placebo", ratio=1 / 32
                ),
            }
            output[signal][f"L{n_patches}"] = {
                arm: _nmse_median(preds[arm], y) for arm in ARMS
            }
    return output


def _train_one(
    mixer: str,
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
    output: Path,
) -> dict:
    ckpt_dir = output.parent / "nope_cells"
    ckpt_path = ckpt_dir / f"v1_{mixer}_s{seed}_steps{steps}_batch{batch_size}.json"
    if ckpt_path.exists():
        print(f"cached {ckpt_path.name}", flush=True)
        return json.loads(ckpt_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 2000)
    model = ToyForecaster(
        "rope", hidden_size=128, num_heads=4, use_rope=mixer == "rope"
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t0 = time.time()
    for _step in range(1, steps + 1):
        xb, yb = sample_mixed_batch(
            rng,
            batch_size=batch_size,
            n_patches=N_TRAIN_PATCHES,
            notches=[NOTCH7],
            noise_std=0.25,
            p_motif=0.35,
            motif_ks=(2, 3, 4, 5, 6, 7),
        )
        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).view(batch_size, N_TRAIN_PATCHES, PATCH).to(device)
        loss = F.mse_loss(model(xt), yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    wall = time.time() - t0
    metrics = _evaluate(model, device)
    result = {
        "mixer": mixer,
        "seed": seed,
        "n_params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "wall_s": round(wall, 1),
        "metrics": metrics,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{mixer:4s} s{seed} ({wall:6.1f}s) | "
        + " | ".join(
            f"{signal} L128 "
            + " ".join(
                f"{arm}={metrics[signal]['L128'][arm]:.4f}"
                for arm in ("single", "ratio_32", "position_placebo_32")
            )
            for signal in metrics
        ),
        flush=True,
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
        f"batch={args.batch}, seeds={args.seeds}",
        flush=True,
    )
    runs = [
        _train_one(mixer, seed, args.steps, args.batch, device, args.output)
        for mixer in MIXERS
        for seed in args.seeds
    ]
    summary: dict[str, dict] = {}
    for mixer in MIXERS:
        sub = [run for run in runs if run["mixer"] == mixer]
        summary[mixer] = {"n_params": sub[0]["n_params"], "metrics": {}}
        for signal in ("repK1_white", "b7"):
            summary[mixer]["metrics"][signal] = {}
            for n_patches in LENGTHS:
                length = f"L{n_patches}"
                summary[mixer]["metrics"][signal][length] = {
                    arm: float(
                        np.median([r["metrics"][signal][length][arm] for r in sub])
                    )
                    for arm in ARMS
                }
                summary[mixer]["metrics"][signal][length]["ranges"] = {
                    arm: [
                        float(min(r["metrics"][signal][length][arm] for r in sub)),
                        float(max(r["metrics"][signal][length][arm] for r in sub)),
                    ]
                    for arm in ARMS
                }
    payload = {
        "design": {
            "device": str(device),
            "steps": args.steps,
            "batch_size": args.batch,
            "seeds": args.seeds,
            "train_context_patches": N_TRAIN_PATCHES,
            "eval_context_patches": list(LENGTHS),
            "notch": list(NOTCH7),
            "corpus": "Exp 07 notch7; identical samples and initialization per seed",
            "ratio": "max(1, round(L/32))",
            "placebo": (
                "ordinary first-patch fillers plus one nearest anti-phase anchor; "
                "same total length and nearest-anchor position as ratio_32"
            ),
        },
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
