"""Controlled pretraining for Experiment 5: notch arms x mixers.

Trains a toy forecaster on the mixture corpus under one notch treatment and
logs early readings every ``--eval-every`` steps: an induction probe (K=2
white-motif copy NMSE, verifies the induction circuit before the notch
results mean anything) and band probes at the notch's copy/rotation edges.
Finished runs are skipped, so interrupted sweeps resume cheaply.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import corpus, data, model  # noqa: E402

ARMS = {"notch7": [data.NOTCH7], "notch8": [data.NOTCH8]}
MIXERS = ("attn", "ssm", "alt")
PROBE_BANDS = (7.0, 7.25, 8.0, 8.25)
N_EVAL = 16
CONTEXT = 512


def nmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(
        ((prediction - target) ** 2).mean(axis=1).sum() / (target**2).mean(axis=1).sum()
    )


def predict(net, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.from_numpy(x)).select(1, -1).numpy()


def probes(net) -> dict:
    rng = np.random.default_rng(123)
    out = {}
    rows = [corpus.cycle_row(rng, CONTEXT, k_grid=(2,)) for _ in range(N_EVAL)]
    x = np.stack([r[0] for r in rows])
    y = np.stack([r[1] for r in rows])
    out["copy_k2_nmse"] = nmse(predict(net, x), y)
    for b in PROBE_BANDS:
        x, y = data.pure_tone_contexts([b], data.phase_grid(), context=CONTEXT)
        out[f"band_{b}_nmse"] = nmse(predict(net, x), y)
    return out


def train(arm: str, mixer: str, seed: int, args) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model.build(mixer)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    log = []
    started = time.time()
    for step in range(1, args.steps + 1):
        x, y = corpus.sample_batch(rng, args.batch, context=CONTEXT, notches=ARMS[arm])
        loss = torch.nn.functional.mse_loss(
            net(torch.from_numpy(x)).select(1, -1), torch.from_numpy(y)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            entry = {
                "step": step,
                "train_loss": loss.item(),
                "seconds": time.time() - started,
                **probes(net),
            }
            log.append(entry)
            print(
                f"{arm}/{mixer}/s{seed} step {step}: loss {entry['train_loss']:.4f} "
                f"copy_k2 {entry['copy_k2_nmse']:.4f}",
                flush=True,
            )
    return net, {"log": log}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=list(ARMS), required=True)
    parser.add_argument("--mixer", choices=list(MIXERS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "outputs")
    args = parser.parse_args(argv)

    stem = f"{args.arm}_{args.mixer}_s{args.seed}"
    ckpt = args.output_dir / "ckpt" / f"{stem}.pt"
    log_path = args.output_dir / f"log_{stem}.json"
    if ckpt.exists() and log_path.exists():
        print(f"skip {stem}: already trained")
        return 0
    net, result = train(args.arm, args.mixer, args.seed, args)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), ckpt)
    log_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {ckpt}")
    print(f"wrote {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
