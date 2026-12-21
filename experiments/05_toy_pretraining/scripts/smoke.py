"""Smoke test: both toy mixers train on notched single-tone data.

Trains ``attn`` (NoPE) and ``ssm`` briefly on the Experiment 5 generator
(uniform bands minus NOTCH7) and checks that next-patch MSE decreases, so a
broken mixer, head, or data path fails loudly here rather than mid-pretraining.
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

from retrieval import data, model  # noqa: E402

STEPS = 300
BATCH = 64
LR = 3e-3


def train_one(mixer: str, device: torch.device) -> dict:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = model.build(mixer).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    losses = []
    started = time.time()
    for _ in range(STEPS):
        x, y = data.training_batch(rng, BATCH, notches=[data.NOTCH7])
        x_t = torch.from_numpy(x).to(device)
        y_t = torch.from_numpy(y).to(device)
        loss = torch.nn.functional.mse_loss(net(x_t)[:, -1], y_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    params = sum(p.numel() for p in net.parameters())
    return {
        "params": params,
        "device": str(device),
        "loss_first10": float(np.mean(losses[:10])),
        "loss_last10": float(np.mean(losses[-10:])),
        "losses": losses,
        "seconds": time.time() - started,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/smoke.json"
    )
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    result = {}
    ok = True
    for mixer in ("attn", "ssm"):
        result[mixer] = train_one(mixer, device)
        first, last = result[mixer]["loss_first10"], result[mixer]["loss_last10"]
        ratio = last / first
        passed = ratio < 0.5
        ok &= passed
        print(
            f"{mixer}: {result[mixer]['params']} params, "
            f"loss {first:.4f} -> {last:.4f} (x{ratio:.3f}) "
            f"in {result[mixer]['seconds']:.1f}s — {'ok' if passed else 'FAIL'}"
        )
    result["steps"] = STEPS
    result["batch"] = BATCH
    result["lr"] = LR
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
