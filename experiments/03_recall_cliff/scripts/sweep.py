"""Slow-rotation context recall cliffs: NMSE vs context length at b = base + 1/M.

Two arms: ``b7`` (OOV notch band 7 + 1/M, parametric fallback expected poor)
and ``b8`` (in-vocabulary band 8 + 1/M, fallback expected good). The arm
contrast separates a generic retrieval miss for L <= M from the notch story.
A known-frequency least-squares reference verifies the task is identifiable
at every L >= 2.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from retrieval import backends, checkpoint, data, probe
from retrieval.io import write_json
from retrieval.metrics import error_cell as cell
from retrieval.metrics import nmse_rows as nmse

HERE = Path(__file__).resolve().parent

ARMS = {"b7": 7.0, "b8": 8.0}
M_GRID = (6, 8, 10, 12)
L_GRID = tuple(range(2, 21))
HORIZON = 32
MODELS = ("timestral", "ciproto")


def oracle_ls(x, band: float, horizon: int = HORIZON):
    return probe.ls_continuation(x, [band], horizon)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    phases = data.phase_grid()
    output = {
        "design": {
            "arms": ARMS,
            "m_grid": list(M_GRID),
            "l_grid": list(L_GRID),
            "n_phase": len(phases),
            "horizon": HORIZON,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "arms": {},
    }
    loaded = {}
    cache = args.output.parent / "cells"
    for arm, base in ARMS.items():
        output["arms"][arm] = {}
        for m in M_GRID:
            band = base + 1.0 / m
            output["arms"][arm][f"M{m}"] = {}
            for length in L_GRID:
                x, y = data.pure_tone_contexts(
                    [band], phases, context=length * data.PATCH, horizon=HORIZON
                )
                entry = {"oracle_ls": cell(nmse(oracle_ls(x, band), y))}
                for name in args.models.split(","):
                    if name not in loaded:
                        print(f"loading {name}", flush=True)
                        loaded[name] = backends.load_model(name, x.shape[1], args.batch)
                    started = time.time()
                    prediction = checkpoint.cached_array(
                        cache,
                        f"{name}_{arm}_M{m}_L{length}",
                        lambda name=name, x=x, m=loaded[name]: backends.forecast(
                            name, m, x, batch=args.batch, horizon=HORIZON
                        ),
                    )
                    entry[name] = cell(nmse(prediction, y))
                    print(
                        f"{arm} M={m} L={length} {name}: "
                        f"median {entry[name]['nmse_median']:.4f} "
                        f"({time.time() - started:.1f}s)",
                        flush=True,
                    )
                output["arms"][arm][f"M{m}"][f"L{length}"] = entry

    for name in list(loaded):
        del loaded[name]
    gc.collect()

    write_json(args.output, output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
