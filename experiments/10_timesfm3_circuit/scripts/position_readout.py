"""Exp 10 screening: forecast the repeated patch from every input position."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sweep import prefix_inputs, provenance, repk1_cases, stats

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH
from retrieval.motifs import motif
from retrieval.timesfm3_circuit import (
    position_readout_timesfm3,
    timesfm3_forward_controls,
    zero_prefix_normalized_gain,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/position_readout_controls.json")
    )
    args = parser.parse_args(argv)
    if args.n_eval <= 0:
        parser.error("--n-eval must be positive")
    cache = args.output.parent / "cells"
    result: dict[str, object] = {
        "design": {
            "n_eval": args.n_eval,
            "target": "the same random patch A at every position",
            "alignment": (
                "number of A patches already observed; prefix R has count zero"
            ),
            "readout": (
                "official median output head, first 32 points at each context token"
            ),
            "provenance": provenance(),
        },
        "arms": {},
    }
    print("loading TimesFM 3.0", flush=True)
    model = load_model("timesfm3")
    bare_x, target = repk1_cases(range(91_000, 91_000 + args.n_eval))
    random_prefix = np.stack(
        [
            motif("white", np.random.default_rng(seed + 800_000))
            for seed in range(91_000, 91_000 + args.n_eval)
        ]
    )
    gain = zero_prefix_normalized_gain(bare_x.shape[1] // PATCH)
    inputs: dict[str, tuple[np.ndarray, int, np.ndarray | None, int | None]] = {
        "bare": (bare_x, 0, None, None),
        "bare_zero_gain": (bare_x, 0, gain, None),
        "zero": (prefix_inputs(bare_x, "zero"), 1, None, None),
        "zero_frozen": (prefix_inputs(bare_x, "zero"), 1, None, 1),
        "random": (
            np.concatenate([random_prefix, bare_x], axis=1).astype(np.float32),
            1,
            None,
            None,
        ),
        "anti_phase": (prefix_inputs(bare_x, "neg_first"), 1, None, None),
    }
    result["design"]["zero_normalized_gain"] = gain.tolist()
    result["design"]["zero_frozen"] = (
        "running statistics frozen after the first real A; "
        "normalized A RMS stays sqrt(2)"
    )
    for arm, (x, prefix, arm_gain, freeze_after) in inputs.items():

        def read_positions(
            x=x, prefix=prefix, arm_gain=arm_gain, freeze_after=freeze_after
        ):
            with timesfm3_forward_controls(
                model,
                context_patches=x.shape[1] // PATCH,
                prefix_patches=prefix,
                normalized_gain=arm_gain,
                freeze_after=freeze_after,
            ):
                return position_readout_timesfm3(model, x)

        positions = cached_array(
            cache,
            f"position_readout_{arm}_{args.n_eval}",
            read_positions,
        )

        def read_truncated(
            length, x=x, prefix=prefix, arm_gain=arm_gain, freeze_after=freeze_after
        ):
            with timesfm3_forward_controls(
                model,
                context_patches=length,
                prefix_patches=prefix,
                normalized_gain=None if arm_gain is None else arm_gain[:length],
                freeze_after=1 if freeze_after is not None and length > 1 else None,
            ):
                return forecast("timesfm3", model, x[:, : length * PATCH], batch=len(x))

        truncated = np.stack(
            [
                cached_array(
                    cache,
                    f"position_readout_truncated_{arm}_{args.n_eval}_{length}",
                    lambda length=length: read_truncated(length),
                )
                for length in range(1, positions.shape[1] + 1)
            ],
            axis=1,
        )
        match_error = float(np.max(np.abs(positions - truncated)))
        if match_error > 1e-4:
            raise RuntimeError(f"{arm} full/truncated readout mismatch: {match_error}")
        errors = np.mean((positions - target[:, None, :]) ** 2, axis=-1) / np.mean(
            target**2, axis=-1, keepdims=True
        )
        start = 0 if prefix else 1
        result["arms"][arm] = {
            "seen_a": list(range(start, start + errors.shape[1])),
            "error": [stats(row) for row in errors.T],
            "truncated_max_abs_error": match_error,
        }
        print(
            f"{arm}: first={np.median(errors[:, 0]):.6f}, "
            f"last={np.median(errors[:, -1]):.6f}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
