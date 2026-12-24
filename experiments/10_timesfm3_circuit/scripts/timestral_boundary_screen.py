"""Probe Timestral boundary-position behaviour and shallow neuron tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, provenance, repk1_cases, stats
from timestral_circuit_attribution import capture_modules, load_cached

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.motifs import motif


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def make_conditions(bare: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    base = bare.reshape(len(bare), 16, 32)
    outlier = np.stack(
        [
            motif("white", np.random.default_rng(s + 800_000))
            for s in range(seed, seed + len(bare))
        ]
    )
    conditions = {"bare": bare.copy()}
    anti_prefix = prefix_inputs(bare, "neg_first")[:, :32].astype(np.float32)
    conditions["anti_p0"] = np.concatenate([anti_prefix, bare], axis=1).astype(
        np.float32
    )
    zero_prefix = np.zeros((len(bare), 32), dtype=np.float32)
    conditions["zero_p0"] = np.concatenate([zero_prefix, bare], axis=1).astype(
        np.float32
    )
    random_prefix = np.concatenate([outlier, bare], axis=1).astype(np.float32)
    conditions["random_p0"] = random_prefix
    for position in (4, 8, 12, 13, 14, 15):
        patches = base.copy()
        patches[:, position] = outlier
        conditions[f"random_p{position}"] = patches.reshape(len(bare), -1)
    return conditions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/timestral_boundary_screen.json"),
    )
    args = parser.parse_args(argv)
    cache = args.output.parent / "timestral_boundary_cells"
    module_cache = args.output.parent / "timestral_module_cells"
    attribution = json.loads(
        (args.output.parent / "timestral_circuit_attribution.json").read_text()
    )
    model = load_model("timestral")
    bare, target = repk1_cases(range(92_000, 92_016))
    conditions = make_conditions(bare, 92_000)
    predictions = {}
    captures = {}
    result: dict[str, object] = {
        "design": {
            "eval_seeds": [92_000, 92_015],
            "context_patches": 16,
            "boundary_positions": [0, 4, 8, 12, 14, 15],
            "target": "the repeated patch A after the context",
            "provenance": provenance(),
        },
        "behaviour": {},
        "neuron_at": 0,
    }
    for name, x in conditions.items():
        prediction = cached_array(
            cache,
            f"timestral_boundary_{name}_prediction",
            lambda x=x: forecast("timestral", model, x, batch=16, horizon=32),
        )
        predictions[name] = prediction
        result["behaviour"][name] = stats(nmse_rows(prediction, target))
        captures[name] = load_cached(
            module_cache,
            f"timestral_boundary_{name}",
            lambda x=x: capture_modules(model, x),
        )
        print(
            f"{name}: NMSE={result['behaviour'][name]['median']:.6f}",
            flush=True,
        )

    train_bare = np.load(module_cache / "timestral_components_train_bare.npz")
    train_anti = np.load(module_cache / "timestral_components_train_anti.npz")
    readout = []
    for branch in (0, 1):
        delta = (
            train_anti["l3_out"][branch, :, 16] - train_bare["l3_out"][branch, :, 15]
        )
        readout.append(unit(delta.mean(axis=0)))
    direction = {}
    final_indices = {
        name: values.shape[1] // 32 - 1 for name, values in conditions.items()
    }
    bare_output = captures["bare"]["l3_out"]
    for name, values in captures.items():
        if name == "bare":
            continue
        projections = []
        cosines = []
        index = final_indices[name]
        for branch in (0, 1):
            delta = values["l3_out"][branch, :, index] - bare_output[branch, :, 15]
            projections.append(np.sum(delta * readout[branch], axis=-1))
            cosines.append(np.sum(unit(delta) * readout[branch], axis=-1))
        direction[name] = {
            "mean_projection": float(np.mean(projections)),
            "mean_cosine": float(np.mean(cosines)),
        }

    top_neurons = []
    for layer in range(4):
        entries = attribution["mlp_neurons"][f"l{layer}_mlp"]["top50"][:5]
        for rank, entry in enumerate(entries):
            neuron = int(entry["neuron"])
            position_mean = {}
            final_mean = {}
            for name, values in captures.items():
                n_context = conditions[name].shape[1] // 32
                activation = values[f"l{layer}_mlp_pre"][:, :, :n_context, neuron]
                mean_position = activation.mean(axis=(0, 1))
                position_mean[name] = mean_position.tolist()
                final_mean[name] = float(mean_position[-1])
            bare_value = final_mean["bare"]
            top_neurons.append(
                {
                    "layer": layer,
                    "neuron": neuron,
                    "rank": rank,
                    "position_mean": position_mean,
                    "final_mean": final_mean,
                    "final_delta": {
                        name: value - bare_value
                        for name, value in final_mean.items()
                        if name != "bare"
                    },
                }
            )
    result["direction"] = direction
    result["top_neurons"] = top_neurons
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
