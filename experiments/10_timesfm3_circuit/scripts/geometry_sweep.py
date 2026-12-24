"""Exp 10: descriptive Q/K/V and residual geometry across random patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, provenance, repk1_cases, stats

from retrieval.backends import load_model
from retrieval.data import PATCH
from retrieval.geometry import trajectory_metrics
from retrieval.motifs import motif
from retrieval.timesfm3_circuit import run_timesfm3

REPRESENTATIONS = ("residual", "q", "k", "v", "q_rope", "k_rope")


def measure(representations: dict[str, np.ndarray]) -> dict[str, object]:
    return {
        name: [
            {
                metric: values.tolist()
                for metric, values in trajectory_metrics(layer).items()
            }
            for layer in representations[name]
        ]
        for name in REPRESENTATIONS
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/geometry_sweep.json")
    )
    args = parser.parse_args(argv)
    if args.n_eval <= 0:
        parser.error("--n-eval must be positive")
    result: dict[str, object] = {
        "design": {
            "n_eval": args.n_eval,
            "representations": list(REPRESENTATIONS),
            "q_k": "pre-RoPE projections",
            "q_rope_k_rope": "post-RoPE and QK-RMSNorm, before per-dimension Q scale",
            "alignment": "prefix token removed; A positions aligned with bare",
            "shared_chance_baseline": 1.0 / args.n_eval,
            "provenance": provenance(),
        },
        "arms": {},
        "deltas": {},
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    print("loading TimesFM 3.0", flush=True)
    model = load_model("timesfm3")
    bare_x, target = repk1_cases(range(91_000, 91_000 + args.n_eval))
    random_prefix = np.stack(
        [
            motif("white", np.random.default_rng(seed + 800_000))
            for seed in range(91_000, 91_000 + args.n_eval)
        ]
    )
    inputs = {
        "bare": bare_x,
        "anti_phase": prefix_inputs(bare_x, "neg_first"),
        "zero": prefix_inputs(bare_x, "zero"),
        "random": np.concatenate([random_prefix, bare_x], axis=1).astype(np.float32),
    }
    bare_representations = None
    for arm, x in inputs.items():
        trace = run_timesfm3(model, x, trace_residuals=True, trace_projections=True)
        assert trace.residuals is not None
        assert trace.projections is not None
        n_context = x.shape[1] // PATCH
        n_prefix = n_context - bare_x.shape[1] // PATCH
        representations = {
            "residual": trace.residuals[:, :, n_prefix:n_context],
            **{
                name: values[:, :, n_prefix:]
                for name, values in trace.projections.items()
            },
        }
        assert all(
            values.shape[1] == bare_x.shape[1] // PATCH
            for values in representations.values()
        )
        result["arms"][arm] = {
            "final_nmse": stats(nmse_rows(trace.prediction, target)),
            "geometry": measure(representations),
        }
        if arm == "bare":
            bare_representations = representations
        else:
            assert bare_representations is not None
            result["deltas"][arm] = measure(
                {
                    name: values - bare_representations[name]
                    for name, values in representations.items()
                }
            )
        save()
        print(f"completed {arm} geometry", flush=True)
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
