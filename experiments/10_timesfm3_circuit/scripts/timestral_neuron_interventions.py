"""Causally transfer or clamp Timestral neurons 719 and 1299."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, provenance, repk1_cases, stats
from timestral_boundary_screen import make_conditions
from timestral_common_direction import run_timestral

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array, load_arrays
from retrieval.io import write_json

NEURONS = ((0, 719), (3, 1299))


def load_trace(cache: Path, name: str) -> dict[str, np.ndarray]:
    return load_arrays(cache, name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/timestral_neuron_interventions.json"),
    )
    args = parser.parse_args(argv)
    cache = args.output.parent / "timestral_neuron_cells"
    module_cache = args.output.parent / "timestral_module_cells"
    model = load_model("timestral")
    bare, target = repk1_cases(range(92_000, 92_016))
    anti = prefix_inputs(bare, "neg_first")
    p14 = make_conditions(bare, 92_000)["random_p14"]
    inputs = {"bare": bare, "anti": anti, "p14": p14}
    traces = {
        "bare": load_trace(module_cache, "timestral_components_eval_bare"),
        "anti": load_trace(module_cache, "timestral_components_eval_anti"),
        "p14": load_trace(module_cache, "timestral_boundary_random_p14"),
    }
    baseline = {}
    for name, x in inputs.items():
        prediction = cached_array(
            cache,
            f"baseline_{name}",
            lambda x=x: forecast("timestral", model, x, batch=16, horizon=32),
        )
        baseline[name] = {
            "prediction": prediction,
            "stats": stats(nmse_rows(prediction, target)),
        }
    result: dict[str, object] = {
        "design": {
            "eval_seeds": [92_000, 92_015],
            "neurons": [f"L{layer}-{neuron}" for layer, neuron in NEURONS],
            "sufficiency": "replace target activations with anti A-run activations",
            "necessity": "replace anti A-run activations with bare activations",
            "provenance": provenance(),
        },
        "baseline": {name: values["stats"] for name, values in baseline.items()},
        "interventions": {},
    }

    def activation(condition: str, layer: int, neuron: int, start: int) -> np.ndarray:
        return traces[condition][f"l{layer}_mlp_pre"][:, :, start : start + 16, neuron]

    def full_anti_edit(layer: int, neuron: int) -> np.ndarray:
        value = traces["anti"][f"l{layer}_mlp_pre"][:, :, :17, neuron].copy()
        value[:, :, 1:17] = activation("bare", layer, neuron, 0)
        return value

    rng = np.random.default_rng(202_612_26)
    random_l0 = int(rng.choice([index for index in range(2048) if index != 719]))
    random_l3 = int(rng.choice([index for index in range(2048) if index != 1299]))
    random_pairs = {
        "random_l0": ((0, random_l0),),
        "random_l3": ((3, random_l3),),
        "random_both": ((0, random_l0), (3, random_l3)),
    }
    selected_pairs = {
        "719": ((0, 719),),
        "1299": ((3, 1299),),
        "both": NEURONS,
    }
    cases = {}
    for label, pairs in selected_pairs.items():
        cases[f"sufficiency_{label}"] = (
            "bare",
            {
                (layer, neuron): activation("anti", layer, neuron, 1)
                for layer, neuron in pairs
            },
        )
        cases[f"p14_{label}"] = (
            "p14",
            {
                (layer, neuron): activation("anti", layer, neuron, 1)
                for layer, neuron in pairs
            },
        )
        cases[f"necessity_{label}"] = (
            "anti",
            {(layer, neuron): full_anti_edit(layer, neuron) for layer, neuron in pairs},
        )
    for label, pairs in random_pairs.items():
        cases[f"sufficiency_{label}"] = (
            "bare",
            {
                (layer, neuron): activation("anti", layer, neuron, 1)
                for layer, neuron in pairs
            },
        )
        cases[f"necessity_{label}"] = (
            "anti",
            {(layer, neuron): full_anti_edit(layer, neuron) for layer, neuron in pairs},
        )
    for name, (base_name, edits) in cases.items():
        prediction = cached_array(
            cache,
            name,
            lambda x=inputs[base_name], edits=edits: run_timestral(
                model, x, neuron_edits=edits
            )[0],
        )
        errors = nmse_rows(prediction, target)
        changed = float(np.max(np.abs(prediction - baseline[base_name]["prediction"])))
        result["interventions"][name] = {
            "base": base_name,
            "stats": stats(errors),
            "max_abs_prediction_change": changed,
        }
        print(
            f"{name}: median={float(np.median(errors)):.6f}, max_change={changed:.6f}",
            flush=True,
        )
    result["random_control_neurons"] = {"l0": random_l0, "l3": random_l3}
    no_edit = run_timestral(model, bare)[0]
    crosscheck = float(np.max(np.abs(no_edit - baseline["bare"]["prediction"])))
    result["no_edit_crosscheck_max_abs_error"] = crosscheck
    if crosscheck > 1e-6:
        raise RuntimeError(f"no-edit crosscheck failed: {crosscheck}")
    if any(
        value["max_abs_prediction_change"] == 0
        for value in result["interventions"].values()
    ):
        raise RuntimeError("a neuron intervention did not change predictions")
    write_json(args.output, result)
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
