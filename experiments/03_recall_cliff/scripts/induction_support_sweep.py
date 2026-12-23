"""Supported non-periodic A→B transitions with independent layout controls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from induction_sweep import (  # noqa: E402
    HORIZON,
    LENGTH,
    MODELS,
    N_SEEDS,
    best_fixed,
    cell,
    nmse,
)

from retrieval import backends, checkpoint, motifs  # noqa: E402

PRIMARY = (0, 8, 13)
SECONDARY = tuple(range(0, 14, 2))
ARMS = ("induction", "supported", "supported_successor_swap")
LAYOUTS = tuple(
    (primary, secondary)
    for primary in PRIMARY
    for secondary in SECONDARY
    if len({primary, primary + 1, secondary, secondary + 1}) == 4
)


def build(primary: int, secondary: int, n_seeds: int):
    cases = {arm: ([], []) for arm in ARMS}
    for seed_idx in range(n_seeds):
        seed = motifs.sequence_seed("white", primary * LENGTH + secondary, seed_idx)
        sparse = motifs.induction_battery(LENGTH, primary, secondary, seed=seed)
        battery = {"induction": sparse["induction"]}
        battery.update(
            motifs.supported_induction_battery(LENGTH, primary, secondary, seed=seed)
        )
        for arm, (context, target) in battery.items():
            cases[arm][0].append(context)
            cases[arm][1].append(target)
    return {
        arm: (np.stack(contexts), np.stack(targets))
        for arm, (contexts, targets) in cases.items()
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE.parent / "outputs/induction_support_sweep.json",
    )
    args = parser.parse_args(argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be positive")
    models = [name for name in args.models.split(",") if name]
    output = {
        "design": {
            "length": LENGTH,
            "primary": list(PRIMARY),
            "secondary": list(SECONDARY),
            "layouts": LAYOUTS,
            "n_seeds": args.n_seeds,
            "arms": list(ARMS),
            "models": models,
            "horizon": HORIZON,
            "support": "two A→B examples; successor swap replaces both with Q",
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "arms": {arm: {"layouts": {}, "by_primary": {}} for arm in ARMS},
    }
    datasets = {}
    for primary, secondary in LAYOUTS:
        layout = f"A{primary}_C{secondary}"
        for arm, (x, y) in build(primary, secondary, args.n_seeds).items():
            datasets[arm, layout] = (x, y)
            output["arms"][arm]["layouts"][layout] = {
                "oracle_nn": cell(nmse(np.stack([motifs.oracle_nn(c) for c in x]), y))
            }

    for arm, result in output["arms"].items():
        layouts = [f"A{p}_C{s}" for p, s in LAYOUTS]
        contexts = np.concatenate([datasets[arm, layout][0] for layout in layouts])
        targets = np.concatenate([datasets[arm, layout][1] for layout in layouts])
        result["fixed_lag"] = best_fixed(contexts, targets, "lag")
        result["fixed_position"] = best_fixed(contexts, targets, "position")
        for kind in ("fixed_lag", "fixed_position"):
            if result[kind]["nmse_median"] < 0.5:
                raise RuntimeError(f"{arm} has a {kind} shortcut; redesign layouts")

    cache = args.output.parent / "cells" / "induction_support_v2"
    for name in models:
        print(f"loading {name}", flush=True)
        model = backends.load_model(name, LENGTH * motifs.PATCH, args.batch)
        for arm in ARMS:
            for primary, secondary in LAYOUTS:
                layout = f"A{primary}_C{secondary}"
                x, y = datasets[arm, layout]
                prediction = checkpoint.cached_array(
                    cache,
                    f"{name}_{arm}_{layout}_N{args.n_seeds}",
                    lambda name=name, model=model, x=x: backends.forecast(
                        name, model, x, batch=args.batch, horizon=HORIZON
                    ),
                )
                output["arms"][arm]["layouts"][layout][name] = cell(nmse(prediction, y))
                print(
                    f"{arm:26s} {layout:9s} {name}: "
                    f"{output['arms'][arm]['layouts'][layout][name]['nmse_median']:.4f}",
                    flush=True,
                )
        del model

    for result in output["arms"].values():
        for primary in PRIMARY:
            layouts = [f"A{primary}_C{s}" for p, s in LAYOUTS if p == primary]
            for name in ("oracle_nn", *models):
                errors = np.concatenate(
                    [result["layouts"][layout][name]["nmse"] for layout in layouts]
                )
                result["by_primary"][str(primary)] = {
                    **result["by_primary"].get(str(primary), {}),
                    name: cell(errors),
                }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
