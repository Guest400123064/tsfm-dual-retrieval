"""Separate TimesFM temporal routing, previous-token OV, and current residual."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from readout_nullspace import capture_timesfm, training_vectors
from sweep import nmse_rows, prefix_inputs, random_prefix_cases

from retrieval.backends import load_model
from retrieval.checkpoint import cached_arrays
from retrieval.io import write_json

LAYER = 18
HEAD = 0
CHANNELS = ("qk", "ov", "qk_ov", "current_residual")


def routing_forward(model, captured, delta=None, donor=None, channels=()):
    import timesfm3.torch.transformer as transformer

    core = model.model
    inputs, kwargs, _ = captured
    n_context = inputs["values"].shape[2] - 2
    layers = list(core.transformer_stack.layers)
    attention = layers[LAYER].seq_attn
    if attention.value_ln is not None:
        raise RuntimeError("OV patching expects unnormalized value projections")
    head_dim = attention.head_dim
    value_slice = slice(HEAD * head_dim, (HEAD + 1) * head_dim)
    state = {}
    current = [None]
    handles = []
    sdpa_states = []
    original_functional = transformer.F

    def seq_pre(layer):
        def hook(_module, _args):
            current[0] = layer

        return hook

    def seq_post(_module, _args, _output):
        current[0] = None

    def layer_output(layer):
        def hook(_module, _args, output):
            value = output[0]
            if layer == LAYER - 1:
                state["current_residual"] = (
                    value[0, 0, n_context - 1].detach().float().cpu().numpy().copy()
                )
            edited = value.clone()
            if delta is not None and layer == 5:
                edited[:, 0, :n_context] += edited.new_tensor(delta).view(1, 1, -1)
            if layer == LAYER - 1 and "current_residual" in channels:
                assert donor is not None
                edited[0, 0, n_context - 1] = edited.new_tensor(
                    donor["current_residual"]
                )
            if (delta is not None and layer == 5) or (
                layer == LAYER - 1 and "current_residual" in channels
            ):
                return (edited, *output[1:])
            return None

        return hook

    def value_output(_module, _args, output):
        state["ov"] = (
            output[0, n_context - 2, value_slice].detach().float().cpu().numpy().copy()
        )
        if not {"ov", "qk_ov"}.intersection(channels):
            return None
        assert donor is not None
        edited = output.clone()
        edited[0, n_context - 2, value_slice] = edited.new_tensor(donor["ov"])
        return edited

    class FunctionalProxy:
        def __getattr__(self, name):
            return getattr(original_functional, name)

        def softmax(self, values, *args, **kwargs):
            result = original_functional.softmax(values, *args, **kwargs)
            if current[0] != LAYER:
                return result
            state["qk"] = (
                result[0, HEAD, n_context - 1].detach().float().cpu().numpy().copy()
            )
            if not {"qk", "qk_ov"}.intersection(channels):
                return result
            assert donor is not None
            edited = result.clone()
            edited[0, HEAD, n_context - 1] = edited.new_tensor(donor["qk"])
            return edited

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.seq_attn.register_forward_pre_hook(seq_pre(index)))
            handles.append(layer.seq_attn.register_forward_hook(seq_post))
            handles.append(layer.register_forward_hook(layer_output(index)))
            for attention_module in (layer.seq_attn, layer.var_attn):
                sdpa_states.append((attention_module, attention_module.use_sdpa))
                attention_module.use_sdpa = False
        handles.append(attention.value_proj.register_forward_hook(value_output))
        transformer.F = FunctionalProxy()  # type: ignore[invalid-assignment]
        output = core.forward(inputs, **kwargs)
        median = model.config.median_quantile_index
        prediction = output["logits"][0, 0, n_context - 1, :32, median]
        prediction = prediction.detach().float().cpu().numpy().copy()
    finally:
        for handle in handles:
            handle.remove()
        for attention_module, use_sdpa in sdpa_states:
            attention_module.use_sdpa = use_sdpa
        transformer.F = original_functional
    if set(state) != {"qk", "ov", "current_residual"}:
        raise RuntimeError(f"incomplete routing trace: {sorted(state)}")
    return prediction, state


def transfer_metrics(prediction, receiver, donor, target_a, target_b):
    contrast = donor - receiver
    denominator = max(float(contrast @ contrast), 1e-30)
    return {
        "nmse_a": float(nmse_rows(prediction[None], target_a[None])[0]),
        "nmse_b": float(nmse_rows(prediction[None], target_b[None])[0]),
        "donor_projection": float((prediction - receiver) @ contrast / denominator),
        "contrast_norm": float(np.linalg.norm(contrast)),
    }


def compute_cell(model, inputs_a, inputs_b, targets, vectors):
    captures_a = {name: capture_timesfm(model, x) for name, x in inputs_a.items()}
    captures_b = {name: capture_timesfm(model, x) for name, x in inputs_b.items()}
    deltas = {
        "bare": None,
        "anti_prefix": None,
        "random_injected": vectors["random"],
        "anti_injected": vectors["anti"],
    }
    states = {}
    arrays = {"target_a": targets[0][0], "target_b": targets[1][0]}
    crosscheck = []
    for condition in deltas:
        for side, captures in (
            ("a", captures_a),
            ("b", captures_b),
        ):
            prediction, state = routing_forward(
                model, captures.get(condition, captures["bare"]), deltas[condition]
            )
            arrays[f"prediction_{condition}_{side}"] = prediction
            states[condition, side] = state
            crosscheck.append(
                np.max(np.abs(prediction - captures[condition][2]))
                if condition in ("bare", "anti_prefix")
                else 0.0
            )
        for channel in CHANNELS:
            prediction, _ = routing_forward(
                model,
                captures_a.get(condition, captures_a["bare"]),
                deltas[condition],
                states[condition, "b"],
                (channel,),
            )
            arrays[f"prediction_{condition}_cross_{channel}"] = prediction
    for condition in ("random_injected", "anti_injected"):
        for channel in CHANNELS:
            prediction, _ = routing_forward(
                model,
                captures_a.get(condition, captures_a["bare"]),
                deltas[condition],
                states["bare", "a"],
                (channel,),
            )
            arrays[f"prediction_{condition}_clamp_{channel}"] = prediction
    arrays["official_crosscheck"] = np.array(crosscheck)
    return arrays


def cell_metrics(arrays):
    record = {"conditions": {}, "clamps": {}}
    for condition in ("bare", "anti_prefix", "random_injected", "anti_injected"):
        receiver = arrays[f"prediction_{condition}_a"]
        donor = arrays[f"prediction_{condition}_b"]
        condition_record = {
            "receiver": transfer_metrics(
                receiver,
                receiver,
                donor,
                arrays["target_a"],
                arrays["target_b"],
            ),
            "cross": {},
        }
        for channel in CHANNELS:
            prediction = arrays[f"prediction_{condition}_cross_{channel}"]
            condition_record["cross"][channel] = transfer_metrics(
                prediction,
                receiver,
                donor,
                arrays["target_a"],
                arrays["target_b"],
            )
        record["conditions"][condition] = condition_record
    for condition in ("random_injected", "anti_injected"):
        record["clamps"][condition] = {
            channel: transfer_metrics(
                arrays[f"prediction_{condition}_clamp_{channel}"],
                arrays[f"prediction_{condition}_a"],
                arrays["prediction_bare_a"],
                arrays["target_a"],
                arrays["target_a"],
            )
            for channel in CHANNELS
        }
    record["official_crosscheck"] = float(np.max(arrays["official_crosscheck"]))
    return record


def summarize(cells):
    if isinstance(cells[0], dict):
        return {key: summarize([cell[key] for cell in cells]) for key in cells[0]}
    values = np.asarray(cells, dtype=float)
    return {
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cross_a_routing.json")
    )
    args = parser.parse_args(argv)
    if args.n_eval <= 0:
        parser.error("n-eval must be positive")
    output = args.output.parent
    vectors = training_vectors(output)["timesfm3"]
    result = {
        "design": {
            "receiver_seeds": [92_000, 92_000 + args.n_eval - 1],
            "donor_seeds": [93_000, 93_000 + args.n_eval - 1],
            "layer": LAYER,
            "head": HEAD,
            "qk": "replace only the last-context attention row",
            "ov": "replace only the previous-context value projection for L18H0",
            "current_residual": "patch the last-context residual entering L18",
            "common_injection": "training-pooled global vector at L5",
            "cross_a": "donor B has the same condition and an independent white patch",
            "clamps": "replace channels in rescued injected A with bare A states",
        },
        "cells": [],
        "summary": {},
    }
    model = load_model("timesfm3")
    for index in range(args.n_eval):
        seed_a = 92_000 + index
        seed_b = 93_000 + index
        bare_a, _, target_a = random_prefix_cases(seed_a, 1)
        bare_b, _, target_b = random_prefix_cases(seed_b, 1)
        inputs_a = {
            "bare": bare_a,
            "anti_prefix": prefix_inputs(bare_a, "neg_first"),
        }
        inputs_b = {
            "bare": bare_b,
            "anti_prefix": prefix_inputs(bare_b, "neg_first"),
        }
        compute = partial(
            compute_cell,
            model,
            inputs_a,
            inputs_b,
            (target_a, target_b),
            vectors,
        )
        arrays = cached_arrays(
            output / "cross_a_cells", f"timesfm3_{seed_a}_{seed_b}", compute
        )
        if np.max(arrays["official_crosscheck"]) > 1e-4:
            raise RuntimeError("routing forward differs from official forecast")
        metrics = cell_metrics(arrays)
        metrics["seed_a"] = seed_a
        metrics["seed_b"] = seed_b
        result["cells"].append(metrics)
        result["summary"] = summarize(result["cells"])
        write_json(args.output, result)
        print(
            f"{seed_a}/{seed_b}: "
            + "; ".join(
                f"{condition} "
                + "/".join(
                    f"{channel}={metrics['conditions'][condition]['cross'][channel]['donor_projection']:.3f}"
                    for channel in CHANNELS
                )
                for condition in ("bare", "anti_prefix", "anti_injected")
            ),
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
