"""Non-periodic OOV induction with query/successor swaps and position sweeps."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import backends, checkpoint, motifs  # noqa: E402

LENGTH = 16
POSITIONS = (0, 2, 4, 6, 8, 10, 12, 13)
QUERY_PRIMARY = 8
N_SEEDS = 32
HORIZON = 32
MODELS = ("timestral", "ciproto")
ARMS = ("induction", "query_swap", "successor_swap")


def nmse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return ((prediction - target) ** 2).mean(axis=1) / (target**2).mean(axis=1)


def cell(error: np.ndarray) -> dict:
    return {
        "nmse_median": float(np.median(error)),
        "nmse_q25": float(np.percentile(error, 25)),
        "nmse_q75": float(np.percentile(error, 75)),
        "nmse": error.tolist(),
    }


def secondary_position(primary: int) -> int:
    return 12 if primary <= 10 else 0


def build(
    primary: int, secondary: int, n_seeds: int, length: int = LENGTH
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cases = {arm: ([], []) for arm in ARMS}
    for seed_idx in range(n_seeds):
        battery = motifs.induction_battery(
            length,
            primary,
            secondary,
            seed=motifs.sequence_seed("white", primary * LENGTH + secondary, seed_idx),
        )
        for arm, (context, target) in battery.items():
            cases[arm][0].append(context)
            cases[arm][1].append(target)
    return {
        arm: (np.stack(contexts), np.stack(targets))
        for arm, (contexts, targets) in cases.items()
    }


def best_fixed(
    contexts: np.ndarray, targets: np.ndarray, kind: str
) -> dict[str, int | dict]:
    patches = contexts.reshape(len(contexts), LENGTH, motifs.PATCH)
    candidates = []
    for index in range(LENGTH):
        prediction = patches[:, index] if kind == "position" else patches[:, -index - 1]
        error = nmse(prediction, targets)
        candidates.append((float(np.median(error)), index, error))
    _, index, error = min(candidates, key=lambda candidate: candidate[0])
    key = "patch_index" if kind == "position" else "patch_lag"
    value = index if kind == "position" else index + 1
    return {key: value, **cell(error)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--positions", default=",".join(map(str, POSITIONS)))
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/induction_sweep.json"
    )
    args = parser.parse_args(argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be positive")
    models = [name for name in args.models.split(",") if name]
    positions = [int(position) for position in args.positions.split(",")]

    positions_by_arm = {
        arm: [
            position
            for position in positions
            if arm != "query_swap" or position not in (QUERY_PRIMARY, QUERY_PRIMARY + 1)
        ]
        for arm in ARMS
    }
    if any(not arm_positions for arm_positions in positions_by_arm.values()):
        parser.error("each arm needs at least one valid bigram position")

    def locations(arm: str, position: int) -> tuple[int, int]:
        if arm == "query_swap":
            return QUERY_PRIMARY, position
        return position, secondary_position(position)

    output = {
        "design": {
            "length": LENGTH,
            "positions": positions,
            "arm_positions": positions_by_arm,
            "locations": {
                arm: {
                    str(position): locations(arm, position)
                    for position in positions_by_arm[arm]
                }
                for arm in ARMS
            },
            "n_seeds": args.n_seeds,
            "arms": list(ARMS),
            "models": models,
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "arms": {
            arm: {
                "positions": {},
                "contexts": [],
                "targets": [],
            }
            for arm in ARMS
        },
    }
    loaded = {}
    cache = args.output.parent / "cells" / "induction"
    for arm in ARMS:
        for position in positions_by_arm[arm]:
            primary, secondary = locations(arm, position)
            x, y = build(primary, secondary, args.n_seeds)[arm]
            output["arms"][arm]["contexts"].append(x)
            output["arms"][arm]["targets"].append(y)
            entry = {
                "oracle_nn": cell(nmse(np.stack([motifs.oracle_nn(c) for c in x]), y))
            }
            for name in models:
                if name not in loaded:
                    print(f"loading {name}", flush=True)
                    loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                started = time.time()
                prediction = checkpoint.cached_array(
                    cache,
                    f"induction_{name}_{arm}_A{primary}_C{secondary}_N{args.n_seeds}",
                    lambda name=name, x=x, model=loaded[name]: backends.forecast(
                        name, model, x, batch=args.batch, horizon=HORIZON
                    ),
                )
                entry[name] = cell(nmse(prediction, y))
                print(
                    f"A={primary} C={secondary} lag={LENGTH - 1 - position} "
                    f"{arm} {name}: median {entry[name]['nmse_median']:.4f} "
                    f"({time.time() - started:.1f}s)",
                    flush=True,
                )
            output["arms"][arm]["positions"][f"P{position}"] = entry

    for arm in ARMS:
        result = output["arms"][arm]
        contexts = np.concatenate(result.pop("contexts"))
        targets = np.concatenate(result.pop("targets"))
        result["fixed_lag"] = best_fixed(contexts, targets, "lag")
        result["fixed_position"] = best_fixed(contexts, targets, "position")
        result["oracle_nn"] = cell(
            nmse(np.stack([motifs.oracle_nn(context) for context in contexts]), targets)
        )

    for name in list(loaded):
        del loaded[name]
    gc.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
