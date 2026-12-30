"""Measure same-A QK/OV sufficiency and necessity at TimesFM L18H0."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from cross_a_routing import routing_forward, summarize, transfer_metrics
from readout_nullspace import capture_timesfm, training_vectors
from sweep import prefix_inputs, random_prefix_cases

from retrieval.backends import load_model
from retrieval.checkpoint import cached_arrays
from retrieval.io import write_json

ARMS = ("actual_anti", "random_injected", "anti_injected")
CHANNELS = ("qk", "ov", "qk_ov")


def align_attention(
    state: dict[str, np.ndarray], source_prefix: bool, target_prefix: bool
) -> dict[str, np.ndarray]:
    if source_prefix == target_prefix:
        return state
    row = state["qk"]
    if source_prefix:
        row = row[1:]
        row = row / row.sum()
    else:
        row = np.concatenate([np.zeros(1, dtype=row.dtype), row])
    return {**state, "qk": row}


def compute_cell(model, bare, anti, target, vectors):
    bare_capture = capture_timesfm(model, bare)
    conditions = {
        "bare": (bare_capture, None),
        "actual_anti": (capture_timesfm(model, anti), None),
        "random_injected": (bare_capture, vectors["random"]),
        "anti_injected": (bare_capture, vectors["anti"]),
    }
    states = {}
    arrays = {"target": target[0], "official_crosscheck": []}
    for name, (captured, delta) in conditions.items():
        prediction, state = routing_forward(model, captured, delta)
        arrays[f"prediction_{name}"] = prediction
        states[name] = state
        if name in ("bare", "actual_anti"):
            arrays["official_crosscheck"].append(
                np.max(np.abs(prediction - captured[2]))
            )
    for arm in ARMS:
        rescued_has_prefix = arm == "actual_anti"
        for direction, base, source, source_prefix, target_prefix in (
            ("sufficiency", "bare", arm, rescued_has_prefix, False),
            ("necessity", arm, "bare", False, rescued_has_prefix),
        ):
            captured, delta = conditions[base]
            patched = align_attention(states[source], source_prefix, target_prefix)
            for channel in CHANNELS:
                prediction, _ = routing_forward(
                    model, captured, delta, patched, (channel,)
                )
                arrays[f"prediction_{arm}_{direction}_{channel}"] = prediction
    arrays["official_crosscheck"] = np.array(arrays["official_crosscheck"])
    return arrays


def cell_metrics(arrays):
    bare = arrays["prediction_bare"]
    record = {}
    for arm in ARMS:
        rescued = arrays[f"prediction_{arm}"]
        arm_record = {
            "bare": transfer_metrics(
                bare, bare, rescued, arrays["target"], arrays["target"]
            ),
            "rescued": transfer_metrics(
                rescued, bare, rescued, arrays["target"], arrays["target"]
            ),
            "sufficiency": {},
            "necessity": {},
        }
        for direction in ("sufficiency", "necessity"):
            for channel in CHANNELS:
                prediction = arrays[f"prediction_{arm}_{direction}_{channel}"]
                arm_record[direction][channel] = transfer_metrics(
                    prediction, bare, rescued, arrays["target"], arrays["target"]
                )
        record[arm] = arm_record
    record["official_crosscheck"] = float(np.max(arrays["official_crosscheck"]))
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/routing_mediation.json")
    )
    args = parser.parse_args(argv)
    if args.n_eval <= 0:
        parser.error("n-eval must be positive")
    output = args.output.parent
    vectors = training_vectors(output)["timesfm3"]
    result = {
        "design": {
            "eval_seeds": [92_000, 92_000 + args.n_eval - 1],
            "layer": 18,
            "head": 0,
            "task": "same-A rescue mediation, without a donor waveform",
            "sufficiency": "bare A receives rescued QK and/or previous-token OV",
            "necessity": "rescued A receives bare QK and/or previous-token OV",
            "actual_anti_alignment": (
                "drop the prefix attention column and renormalize the 16 A positions; "
                "reverse patches assign zero prefix weight"
            ),
            "projection": "zero is bare forecast; one is intact rescued forecast",
        },
        "cells": [],
        "summary": {},
    }
    model = load_model("timesfm3")
    for index in range(args.n_eval):
        seed = 92_000 + index
        bare, _, target = random_prefix_cases(seed, 1)
        anti = prefix_inputs(bare, "neg_first")
        compute = partial(compute_cell, model, bare, anti, target, vectors)
        arrays = cached_arrays(output / "mediation_cells", f"timesfm3_{seed}", compute)
        if np.max(arrays["official_crosscheck"]) > 1e-4:
            raise RuntimeError("routing forward differs from official forecast")
        metrics = cell_metrics(arrays)
        metrics["seed"] = seed
        result["cells"].append(metrics)
        result["summary"] = summarize(result["cells"])
        write_json(args.output, result)
        print(
            f"{seed}: "
            + "; ".join(
                f"{arm} sufficiency "
                + "/".join(
                    f"{channel}={metrics[arm]['sufficiency'][channel]['nmse_a']:.4f}"
                    for channel in CHANNELS
                )
                + f", intact={metrics[arm]['rescued']['nmse_a']:.4f}"
                for arm in ARMS
            ),
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
