"""Exp 10 follow-up: position-specific head and residual causal tracing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sweep import cycle_cases, nmse_rows, prefix_inputs, provenance, repk1_cases, stats

from retrieval.backends import load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH
from retrieval.timesfm3_circuit import run_timesfm3

KEY_HEADS = {"successor": (1, 7), "previous": (18, 0)}
REGIONS = ("last_input", "forecast", "suffix")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("outputs/path_sweep.json"))
    args = parser.parse_args(argv)
    if args.n_eval <= 0:
        parser.error("--n-eval must be positive")
    cache = args.output.parent / "path_cells"
    cache.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "design": {
            "n_eval": args.n_eval,
            "regions": list(REGIONS),
            "readout": "TimesFM3 stitching reads logits at the last context token",
            "residual": "layer output, last context token only",
            "provenance": provenance(),
        }
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    def predict(name: str, x, **kwargs) -> np.ndarray:
        return cached_array(
            cache,
            name,
            lambda: run_timesfm3(model, x, **kwargs).prediction,
        )

    print("loading TimesFM 3.0", flush=True)
    model = load_model("timesfm3")
    base_x, base_y, swap_x, swap_y = cycle_cases(range(81_000, 81_000 + args.n_eval))
    bare_x, rescue_y = repk1_cases(range(91_000, 91_000 + args.n_eval))
    prefix_x = prefix_inputs(bare_x, "neg_first")
    tasks = {
        "cycle": {
            "base": (base_x, base_y),
            "swap": (swap_x, swap_y),
        },
        "rescue": {
            "bare": (bare_x, rescue_y),
            "prefix": (prefix_x, rescue_y),
        },
    }
    directions = {
        "cycle": (("base", "swap"), ("swap", "base")),
        "rescue": (("bare", "prefix"), ("prefix", "bare")),
    }
    traces = {
        task: {
            arm: run_timesfm3(
                model,
                x,
                trace_attention=True,
                trace_heads=list(KEY_HEADS.values()),
                trace_residuals=task == "rescue",
            )
            for arm, (x, _target) in arms.items()
        }
        for task, arms in tasks.items()
    }

    for task, arms in tasks.items():
        task_result: dict[str, object] = {"clean": {}, "heads": {}, "attention": {}}
        for arm, (_x, target) in arms.items():
            trace = traces[task][arm]
            assert trace.attention is not None
            task_result["clean"][arm] = stats(nmse_rows(trace.prediction, target))
            n_context = arms[arm][0].shape[1] // PATCH
            for label, (layer, head) in KEY_HEADS.items():
                probabilities = trace.attention[layer, :, head, n_context - 1]
                previous = probabilities[:, n_context - 2]
                entropy = -np.sum(
                    probabilities * np.log(np.clip(probabilities, 1e-12, None)), axis=-1
                )
                task_result["attention"].setdefault(label, {})[arm] = {
                    "query": "last context token",
                    "previous_token_mass": stats(previous),
                    "entropy": stats(entropy),
                }
        for label, head in KEY_HEADS.items():
            head_result: dict[str, object] = {"ablation": {}, "patching": {}}
            for region in ("all", "last_input", "forecast"):
                for arm, (x, target) in arms.items():
                    prediction = predict(
                        f"{task}_{label}_ablate_{region}_{arm}",
                        x,
                        ablate=[head],
                        ablate_region=region,
                    )
                    head_result["ablation"].setdefault(region, {})[arm] = stats(
                        nmse_rows(prediction, target)
                    )
            for region in REGIONS:
                for target_arm, source_arm in directions[task]:
                    x, target = arms[target_arm]
                    source = traces[task][source_arm].head_outputs[head]
                    prediction = predict(
                        f"{task}_{label}_patch_{region}_{source_arm}_to_{target_arm}",
                        x,
                        patch={head: source},
                        patch_region=region,
                    )
                    head_result["patching"].setdefault(region, {})[
                        f"{source_arm}_to_{target_arm}"
                    ] = stats(nmse_rows(prediction, target))
            task_result["heads"][label] = head_result
        result[task] = task_result
        save()
        print(f"completed {task} position-specific head tracing", flush=True)

    upstream_result: dict[str, object] = {}
    head = KEY_HEADS["successor"]
    for position in range(base_x.shape[1] // PATCH):
        region = f"input:{position}"
        position_result: dict[str, object] = {"ablation": {}, "patching": {}}
        for arm, (x, target) in tasks["cycle"].items():
            prediction = predict(
                f"cycle_successor_ablate_input_{position:02d}_{arm}",
                x,
                ablate=[head],
                ablate_region=region,
            )
            position_result["ablation"][arm] = stats(nmse_rows(prediction, target))
        for target_arm, source_arm in directions["cycle"]:
            x, target = tasks["cycle"][target_arm]
            prediction = predict(
                f"cycle_successor_patch_input_{position:02d}_{source_arm}_to_{target_arm}",
                x,
                patch={head: traces["cycle"][source_arm].head_outputs[head]},
                patch_region=region,
            )
            position_result["patching"][f"{source_arm}_to_{target_arm}"] = stats(
                nmse_rows(prediction, target)
            )
        upstream_result[str(position)] = position_result
        result["cycle_upstream"] = upstream_result
        save()
        print(f"completed L1H7 input position {position}/15", flush=True)

    residual_result: dict[str, object] = {}
    for layer in range(20):
        layer_result: dict[str, object] = {}
        for target_arm, source_arm in directions["rescue"]:
            x, target = tasks["rescue"][target_arm]
            source = traces["rescue"][source_arm].residuals[layer]
            prediction = predict(
                f"residual_L{layer:02d}_{source_arm}_to_{target_arm}_last_input",
                x,
                residual_patch={layer: source},
                residual_region="last_input",
            )
            layer_result[f"{source_arm}_to_{target_arm}"] = stats(
                nmse_rows(prediction, target)
            )
        residual_result[str(layer)] = layer_result
        result["residual_rescue"] = residual_result
        save()
        print(f"completed residual layer {layer}/19", flush=True)
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
