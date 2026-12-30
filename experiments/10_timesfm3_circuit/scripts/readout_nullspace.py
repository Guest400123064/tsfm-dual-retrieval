"""Measure local readout geometry and causal visible/null components."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sweep import nmse_rows, prefix_inputs, random_prefix_cases
from timestral_common_direction import aligned_branch

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_arrays, load_arrays
from retrieval.geometry import pooled_direction_offsets, unit
from retrieval.io import write_json
from retrieval.readout import split_readout

ARMS = ("random", "anti")
SCALES = (0.01, 0.1, 1.0)


def tag(value: float) -> str:
    return str(value).replace(".", "p")


def jacobian(output: torch.Tensor, inputs: tuple[torch.Tensor, ...]) -> np.ndarray:
    rows = []
    for index in range(output.numel()):
        gradients = torch.autograd.grad(
            output.reshape(-1)[index], inputs, retain_graph=True
        )
        rows.append(
            torch.cat([gradient.reshape(-1) for gradient in gradients])
            .detach()
            .float()
            .cpu()
            .numpy()
        )
    return np.stack(rows)


def training_vectors(output: Path) -> dict[str, dict[str, np.ndarray]]:
    vectors = {"timesfm3": {}, "timestral": {}}
    for arm in ARMS:
        bare = load_arrays(output / "offset_cells", "train_bare_16_residuals")["data"][
            5, :, :16
        ]
        prefix = load_arrays(output / "offset_cells", f"train_{arm}_16_residuals")[
            "data"
        ][5, :, 1:17]
        offset = (prefix - bare).mean(axis=0)
        vectors["timesfm3"][arm] = pooled_direction_offsets(offset)["global_vector"][
            0
        ].astype(np.float32)
        branches = []
        for branch in range(2):
            bare = aligned_branch(
                load_arrays(
                    output / "timestral_cells", "timestral_train_bare_residuals"
                )["data"],
                branch,
                False,
            )[3]
            prefix = aligned_branch(
                load_arrays(
                    output / "timestral_cells", f"timestral_train_{arm}_residuals"
                )["data"],
                branch,
                True,
            )[3]
            branches.append((prefix - bare).mean(axis=(0, 1)))
        vectors["timestral"][arm] = np.stack(branches).astype(np.float32).reshape(-1)
    return vectors


def capture_timesfm(model, x: np.ndarray):
    core = model.model
    captured = []
    original_forward = core.forward

    def capturing_forward(*args, **kwargs):
        captured.append((args, kwargs))
        return original_forward(*args, **kwargs)

    try:
        core.forward = capturing_forward
        official = forecast("timesfm3", model, x, batch=1)
    finally:
        core.forward = original_forward
    if len(captured) != 1:
        raise RuntimeError("expected one TimesFM forward pass")
    args, captured_kwargs = captured[0]
    inputs = {name: value.detach().clone() for name, value in args[0].items()}
    kwargs = {
        name: value.detach().clone() if isinstance(value, torch.Tensor) else value
        for name, value in captured_kwargs.items()
    }
    return inputs, kwargs, official[0]


def forward_timesfm(model, captured, delta: torch.Tensor | None = None):
    core = model.model
    inputs, kwargs, _ = captured
    n_context = inputs["values"].shape[2] - 2
    heads = []
    handles = []
    if delta is not None:

        def inject(_module, _args, output):
            value = output[0].clone()
            value[:, 0, :n_context] += delta.view(1, 1, -1)
            return (value, *output[1:])

        handles.append(core.transformer_stack.layers[5].register_forward_hook(inject))

    def capture_head(_module, args):
        heads.append(args[0])

    handles.append(core.output_head.register_forward_pre_hook(capture_head))
    try:
        output = core.forward(inputs, **kwargs)
        median = model.config.median_quantile_index
        prediction = output["logits"][0, 0, n_context - 1, :32, median]
    finally:
        for handle in handles:
            handle.remove()
    if len(heads) != 1:
        raise RuntimeError("expected one TimesFM head input")
    return prediction, (heads[0],)


def forward_timestral(model, x: np.ndarray, delta: torch.Tensor | None = None):
    core = model.model
    values = torch.from_numpy(np.asarray(x, dtype=np.float32))
    observed = torch.ones_like(values, dtype=torch.bool)
    groups = torch.zeros(values.shape[0], dtype=torch.long)
    n_context = values.shape[1] // core.config.patch_size
    calls = [-1]
    heads = []
    handles = []

    def start_call(_module, _args):
        calls[0] += 1

    handles.append(core.transformer.register_forward_pre_hook(start_call))
    if delta is not None:

        def inject(_module, _args, output):
            edited = output.clone()
            edited[:, :n_context] += delta.reshape(2, -1)[calls[0]].view(1, 1, -1)
            return edited

        handles.append(core.transformer.layers[3].register_forward_hook(inject))

    def capture_head(_module, args):
        heads.append(args[0])

    handles.append(core.head.register_forward_pre_hook(capture_head))
    try:
        plus = core._predict_context_only(values, observed, groups, 1)
        mirrored = core._predict_context_only(-values, observed, groups, 1)
        median = core.config.quantile_knots.index(0.5)
        prediction = (0.5 * (plus - mirrored))[0, :, median]
    finally:
        for handle in handles:
            handle.remove()
    if calls[0] != 1 or len(heads) != 2:
        raise RuntimeError("expected two Timestral branches and head inputs")
    return prediction, tuple(heads)


def evaluate_without_grad(forward, delta: np.ndarray | None = None):
    with torch.no_grad():
        prediction, heads = forward(
            None
            if delta is None
            else torch.from_numpy(np.asarray(delta, dtype=np.float32))
        )
    return (
        prediction.detach().cpu().numpy().copy(),
        np.concatenate(
            [head.detach().float().cpu().numpy().reshape(-1) for head in heads]
        ),
    )


def compute_timesfm_cell(model, inputs, target, vectors):
    captures = {arm: capture_timesfm(model, x) for arm, x in inputs.items()}
    dimensions = vectors["random"].size
    delta = torch.zeros(dimensions, requires_grad=True)
    prediction, heads = forward_timesfm(model, captures["bare"], delta)
    n_context = captures["bare"][0]["values"].shape[2] - 2
    j_head = jacobian(prediction, heads).reshape(
        32, heads[0].numel() // dimensions, dimensions
    )[:, n_context - 1]

    def evaluate(captured, values=None):
        pred, head = evaluate_without_grad(
            lambda delta: forward_timesfm(model, captured, delta), values
        )
        context = captured[0]["values"].shape[2] - 2
        head = head.reshape(-1, dimensions)[context - 1]
        return pred, head

    arrays = {
        "j_tail": jacobian(prediction, (delta,)),
        "j_head": j_head,
        "target": target[0],
    }
    arrays["prediction_bare"], arrays["head_bare"] = evaluate(captures["bare"])
    for arm in ARMS:
        actual_prediction, actual_head = evaluate(captures[arm])
        arrays[f"prediction_{arm}_actual"] = actual_prediction
        arrays[f"head_{arm}_actual"] = actual_head
        vector = vectors[arm]
        split = split_readout(arrays["j_tail"], vector)
        arrays[f"vector_{arm}"] = vector
        arrays[f"visible_{arm}"] = split["visible"].astype(np.float32)
        arrays[f"null_{arm}"] = split["null"].astype(np.float32)
        for scale in SCALES:
            pred, head = evaluate(captures["bare"], scale * vector)
            arrays[f"prediction_{arm}_scale_{tag(scale)}"] = pred
            if scale == 1.0:
                arrays[f"head_{arm}_full"] = head
        for component in ("visible", "null"):
            pred, _ = evaluate(captures["bare"], arrays[f"{component}_{arm}"])
            arrays[f"prediction_{arm}_{component}"] = pred
    arrays["official_crosscheck"] = np.array(
        [
            np.max(np.abs(arrays["prediction_bare"] - captures["bare"][2])),
            *[
                np.max(np.abs(arrays[f"prediction_{arm}_actual"] - captures[arm][2]))
                for arm in ARMS
            ],
        ]
    )
    return arrays


def compute_timestral_cell(model, inputs, target, vectors):
    dimensions = vectors["random"].size
    delta = torch.zeros(dimensions, requires_grad=True)
    prediction, heads = forward_timestral(model, inputs["bare"], delta)
    arrays = {
        "j_tail": jacobian(prediction, (delta,)),
        "j_head": jacobian(prediction, heads),
        "target": target[0],
    }
    for arm in ("bare", *ARMS):
        pred, head = evaluate_without_grad(
            lambda delta, arm=arm: forward_timestral(model, inputs[arm], delta)
        )
        official = forecast("timestral", model, inputs[arm], batch=1, horizon=32)[0]
        arrays[f"official_{arm}_crosscheck"] = np.array(np.max(np.abs(pred - official)))
        arrays[f"prediction_{arm}"] = pred
        arrays[f"head_{arm}"] = head
    arrays["prediction_bare"] = arrays.pop("prediction_bare")
    arrays["head_bare"] = arrays.pop("head_bare")
    for arm in ARMS:
        arrays[f"prediction_{arm}_actual"] = arrays.pop(f"prediction_{arm}")
        arrays[f"head_{arm}_actual"] = arrays.pop(f"head_{arm}")
        vector = vectors[arm]
        split = split_readout(arrays["j_tail"], vector)
        arrays[f"vector_{arm}"] = vector
        arrays[f"visible_{arm}"] = split["visible"].astype(np.float32)
        arrays[f"null_{arm}"] = split["null"].astype(np.float32)
        for scale in SCALES:
            pred, head = evaluate_without_grad(
                lambda delta: forward_timestral(model, inputs["bare"], delta),
                scale * vector,
            )
            arrays[f"prediction_{arm}_scale_{tag(scale)}"] = pred
            if scale == 1.0:
                arrays[f"head_{arm}_full"] = head
        for component in ("visible", "null"):
            pred, _ = evaluate_without_grad(
                lambda delta, component=component: forward_timestral(
                    model, inputs["bare"], delta
                ),
                arrays[f"{component}_{arm}"],
            )
            arrays[f"prediction_{arm}_{component}"] = pred
    arrays["official_crosscheck"] = np.array(
        [
            arrays["official_bare_crosscheck"],
            arrays["official_random_crosscheck"],
            arrays["official_anti_crosscheck"],
        ]
    )
    return arrays


def normalized_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(
        np.linalg.norm(actual - expected) / max(float(np.linalg.norm(actual)), 1e-30)
    )


def visible_fraction(split: dict[str, np.ndarray | int]) -> float:
    return float(
        np.sum(split["visible"] ** 2)
        / max(float(np.sum((split["visible"] + split["null"]) ** 2)), 1e-30)
    )


def cell_metrics(arrays: dict[str, np.ndarray]) -> dict[str, object]:
    bare = arrays["prediction_bare"]
    record: dict[str, object] = {
        "tail_rank": int(
            split_readout(arrays["j_tail"], arrays["vector_random"])["rank"]
        ),
        "head_rank": int(split_readout(arrays["j_head"], arrays["head_bare"])["rank"]),
        "bare_nmse": float(nmse_rows(bare[None], arrays["target"][None])[0]),
        "arms": {},
    }
    rng = np.random.default_rng(203_001)
    for arm in ARMS:
        vector = arrays[f"vector_{arm}"]
        tail_split = split_readout(arrays["j_tail"], vector)
        control = rng.normal(size=vector.size)
        control *= np.linalg.norm(vector) / np.linalg.norm(control)
        control_split = split_readout(arrays["j_tail"], control)
        arm_record: dict[str, object] = {
            "vector_rms": float(np.sqrt(np.mean(vector**2))),
            "tail_visible_fraction": visible_fraction(tail_split),
            "control_tail_visible_fraction": visible_fraction(control_split),
            "tail_output_sensitivity": float(
                np.linalg.norm(arrays["j_tail"] @ vector) / np.linalg.norm(vector)
            ),
            "control_tail_output_sensitivity": float(
                np.linalg.norm(arrays["j_tail"] @ control) / np.linalg.norm(control)
            ),
            "scales": {},
            "components": {},
            "final_readout": {},
        }
        for scale in SCALES:
            prediction = arrays[f"prediction_{arm}_scale_{tag(scale)}"]
            actual_delta = prediction - bare
            linear_delta = scale * (arrays["j_tail"] @ vector)
            arm_record["scales"][tag(scale)] = {
                "nmse": float(nmse_rows(prediction[None], arrays["target"][None])[0]),
                "output_change": float(np.linalg.norm(actual_delta)),
                "linearized_relative_error": normalized_error(
                    actual_delta, linear_delta
                ),
                "linearized_cosine": float(unit(actual_delta) @ unit(linear_delta)),
            }
        for component in ("full", "visible", "null"):
            prediction = (
                arrays[f"prediction_{arm}_scale_1p0"]
                if component == "full"
                else arrays[f"prediction_{arm}_{component}"]
            )
            arm_record["components"][component] = {
                "nmse": float(nmse_rows(prediction[None], arrays["target"][None])[0]),
                "output_change": float(np.linalg.norm(prediction - bare)),
            }
        for condition in ("actual", "full"):
            head_delta = arrays[f"head_{arm}_{condition}"] - arrays["head_bare"]
            prediction = arrays[
                f"prediction_{arm}_{'actual' if condition == 'actual' else 'scale_1p0'}"
            ]
            split = split_readout(arrays["j_head"], head_delta)
            actual_delta = prediction - bare
            linear_delta = arrays["j_head"] @ head_delta
            arm_record["final_readout"][condition] = {
                "visible_fraction": visible_fraction(split),
                "linearized_relative_error": normalized_error(
                    actual_delta, linear_delta
                ),
                "nmse": float(nmse_rows(prediction[None], arrays["target"][None])[0]),
            }
        record["arms"][arm] = arm_record
    return record


def summarize(cells: list[dict[str, object]]):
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
        "--models", nargs="+", choices=("timesfm3", "timestral"), default=None
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/readout_nullspace.json")
    )
    args = parser.parse_args(argv)
    if args.n_eval <= 0:
        parser.error("n-eval must be positive")
    models = args.models or ["timesfm3", "timestral"]
    output = args.output.parent
    vectors = training_vectors(output)
    result = {
        "design": {
            "eval_seeds": [92_000, 92_000 + args.n_eval - 1],
            "timesfm3_layer": 5,
            "timestral_layer": 3,
            "injection": "one training-pooled global vector added at every A position",
            "tail_jacobian": (
                "official median forecast with respect to the injected vector"
            ),
            "head_jacobian": (
                "official median forecast with respect to final head inputs"
            ),
            "scales": list(SCALES),
            "components": "sample-specific SVD row/null split of each tail Jacobian",
        },
        "models": {},
    }
    for name in models:
        print(f"loading {name}", flush=True)
        model = load_model(name)
        result["models"][name] = {"cells": [], "summary": {}}
        for index in range(args.n_eval):
            seed = 92_000 + index
            bare, random, target = random_prefix_cases(seed, 1)
            inputs = {
                "bare": bare,
                "random": random,
                "anti": prefix_inputs(bare, "neg_first"),
            }
            compute = (
                compute_timesfm_cell if name == "timesfm3" else compute_timestral_cell
            )
            compute_cell = partial(compute, model, inputs, target, vectors[name])
            arrays = cached_arrays(
                output / "readout_cells",
                f"{name}_{seed}",
                compute_cell,
            )
            if np.max(arrays["official_crosscheck"]) > 1e-4:
                raise RuntimeError(f"{name} differentiable/official forecast mismatch")
            metrics = cell_metrics(arrays)
            metrics["seed"] = seed
            metrics["official_crosscheck"] = float(
                np.max(arrays["official_crosscheck"])
            )
            result["models"][name]["cells"].append(metrics)
            result["models"][name]["summary"] = summarize(
                result["models"][name]["cells"]
            )
            write_json(args.output, result)
            print(
                f"{name} {seed}: "
                + "; ".join(
                    f"{arm} visible="
                    f"{metrics['arms'][arm]['tail_visible_fraction']:.4f}, "
                    f"NMSE full/visible/null="
                    f"{metrics['arms'][arm]['components']['full']['nmse']:.4f}/"
                    f"{metrics['arms'][arm]['components']['visible']['nmse']:.4f}/"
                    f"{metrics['arms'][arm]['components']['null']['nmse']:.4f}"
                    for arm in ARMS
                ),
                flush=True,
            )
        del model
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
