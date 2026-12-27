"""Measure and causally test common Timestral prefix-minus-bare residual directions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sweep import (
    nmse_rows,
    prefix_inputs,
    provenance,
    random_prefix_cases,
    stats,
)

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.geometry import direction_metrics, unit
from retrieval.io import write_json


def run_timestral(
    model,
    x: np.ndarray,
    residual_add=None,
    neuron_edits=None,
    trace: bool = False,
):
    """Run symmetric Timestral inference with residual and neuron interventions."""
    x = np.asarray(x, dtype=np.float32)
    core = model.model
    transformer = core.transformer
    layers = list(transformer.layers)
    n_context = x.shape[1] // core.config.patch_size
    calls = [-1]
    residuals = [[], []]
    handles = []

    def start_call(_module, _args):
        calls[0] += 1

    handles.append(transformer.register_forward_pre_hook(start_call))

    for index, layer in enumerate(layers):

        def block_hook(_module, _args, output, index=index):
            call = calls[0]
            if not 0 <= call < 2:
                raise RuntimeError(f"unexpected Timestral forward call {call}")
            if trace:
                residuals[call].append(
                    output.detach()[:, : n_context + 1].float().cpu().numpy().copy()
                )
            if residual_add is None or index not in residual_add:
                return None
            values = np.asarray(residual_add[index], dtype=np.float32)
            if values.ndim != 4 or values.shape[0] != 2:
                raise ValueError(
                    "residual addition must be (2, 1|batch, context, dims)"
                )
            addition = values[call]
            if addition.ndim != 3 or addition.shape[1] != n_context:
                raise ValueError("branch addition must be (1|batch, context, dims)")
            edited = output.clone()
            edited[:, :n_context] += output.new_tensor(addition).expand(
                output.shape[0], -1, -1
            )
            return edited

        handles.append(layer.register_forward_hook(block_hook))
        layer_edits = {
            neuron: np.asarray(values, dtype=np.float32)
            for (edit_layer, neuron), values in (neuron_edits or {}).items()
            if edit_layer == index
        }
        if layer_edits:
            for values in layer_edits.values():
                if (
                    values.ndim != 3
                    or values.shape[0] != 2
                    or values.shape[1] not in (1, len(x))
                    or values.shape[2] != n_context
                ):
                    raise ValueError(
                        "neuron edits must be (2, 1|batch, context) per neuron"
                    )

            def neuron_hook(_module, args, edits=layer_edits):
                call = calls[0]
                if not 0 <= call < 2:
                    raise RuntimeError(f"unexpected Timestral forward call {call}")
                value = args[0].clone()
                for neuron, values in edits.items():
                    replacement = values[call]
                    if replacement.shape[0] == 1:
                        replacement = np.repeat(replacement, len(x), axis=0)
                    value[:, :n_context, neuron] = value.new_tensor(replacement)
                return (value,)

            handles.append(layer.mlp.w3.register_forward_pre_hook(neuron_hook))
    try:
        prediction = forecast("timestral", model, x, batch=len(x), horizon=32)
    finally:
        for handle in handles:
            handle.remove()
    if calls[0] != 1:
        raise RuntimeError(f"expected two symmetric forwards, got {calls[0] + 1}")
    if not trace:
        return prediction, None
    return prediction, np.stack(
        [np.stack(values, axis=0) for values in residuals], axis=0
    )


def aligned_branch(trace: np.ndarray, branch: int, prefix: bool) -> np.ndarray:
    selected = slice(1, 17) if prefix else slice(0, 16)
    return trace[branch, :, :, selected]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-train", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/timestral_common_direction.json"),
    )
    args = parser.parse_args(argv)
    if args.n_train < 2 or args.n_eval <= 0:
        parser.error("need at least two training rows and one evaluation row")
    if (args.n_train, args.n_eval) != (16, 16):
        parser.error("frozen alignment requires 16 train/eval rows")
    cache = args.output.parent / "timestral_cells"
    baseline_stats: dict[str, dict[str, float | list[float]]] = {}
    branch_records = []
    layer_rows = []
    result: dict[str, object] = {
        "design": {
            "n_train": args.n_train,
            "n_eval": args.n_eval,
            "train_seeds": [91_000, 91_015],
            "eval_seeds": [92_000, 92_015],
            "branches": "plus and mirrored symmetric forwards analyzed separately",
            "intervention": (
                "each branch receives its own mean train offset at one layer, "
                "at all context positions"
            ),
            "provenance": provenance(),
        },
        "baseline": baseline_stats,
        "branches": branch_records,
        "layers": layer_rows,
    }

    def save() -> None:
        write_json(args.output, result)

    print("loading Timestral", flush=True)
    model = load_model("timestral")
    traces = {}
    inputs = {}
    eval_target = np.empty(0, dtype=np.float32)
    for split, seed in (("train", 91_000), ("eval", 92_000)):
        bare, random, target = random_prefix_cases(seed, 16)
        inputs[split] = {
            "bare": bare,
            "random": random,
            "anti": prefix_inputs(bare, "neg_first"),
        }
        if split == "eval":
            eval_target = target
        for arm, x in inputs[split].items():
            name = f"{split}_{arm}"
            traces[name] = cached_array(
                cache,
                f"timestral_{name}_residuals",
                lambda model=model, x=x: run_timestral(model, x, trace=True)[1],
            )
            print(f"captured {name}", flush=True)
    baseline_predictions = {}
    for arm in ("bare", "random", "anti"):
        baseline_predictions[arm] = cached_array(
            cache,
            f"timestral_eval_{arm}_prediction",
            lambda arm=arm: forecast(
                "timestral", model, inputs["eval"][arm], batch=16, horizon=32
            ),
        )
        baseline_stats[arm] = stats(nmse_rows(baseline_predictions[arm], eval_target))

    branch_offsets = {}
    branch_summary = {}
    for branch, branch_name in enumerate(("plus", "mirror")):
        offsets = {}
        branch_record = {"name": branch_name}
        summaries = {}
        for arm in ("random", "anti"):
            train_delta = aligned_branch(traces[f"train_{arm}"], branch, True) - (
                aligned_branch(traces["train_bare"], branch, False)
            )
            eval_delta = aligned_branch(traces[f"eval_{arm}"], branch, True) - (
                aligned_branch(traces["eval_bare"], branch, False)
            )
            offsets[arm] = train_delta.mean(axis=1)
            pairwise, energy, rms = direction_metrics(train_delta)
            alignment = np.sum(
                unit(eval_delta) * unit(offsets[arm])[:, None], axis=-1
            ).mean(axis=1)
            branch_record[f"{arm}_directions"] = {
                "train_pairwise_cosine": pairwise.tolist(),
                "train_common_energy": energy.tolist(),
                "train_offset_rms": rms.tolist(),
                "eval_to_train_offset_cosine": alignment.tolist(),
            }
            summaries[arm] = (
                float(np.median(alignment)),
                float(np.mean(energy)),
            )
        cross = np.sum(unit(offsets["random"]) * unit(offsets["anti"]), axis=-1)
        branch_record["random_to_anti_offset_cosine"] = cross.tolist()
        branch_offsets[branch_name] = offsets
        branch_summary[branch_name] = summaries
        branch_records.append(branch_record)
    save()
    for branch_name in ("plus", "mirror"):
        for arm in ("random", "anti"):
            alignment, energy = branch_summary[branch_name][arm]
            print(
                f"{branch_name} {arm}: alignment={alignment:.4f}, energy={energy:.4f}",
                flush=True,
            )

    offsets = {
        arm: np.stack(
            [branch_offsets[name][arm] for name in ("plus", "mirror")], axis=0
        )
        for arm in ("random", "anti")
    }
    rng = np.random.default_rng(202_612_24)
    controls = {}
    for arm in ("random", "anti"):
        control = rng.normal(size=offsets[arm].shape)
        control *= np.sqrt(
            np.mean(offsets[arm] ** 2, axis=-1, keepdims=True)
            / np.maximum(np.mean(control**2, axis=-1, keepdims=True), 1e-30)
        )
        controls[arm] = control
    n_context = inputs["eval"]["bare"].shape[1] // model.model.config.patch_size
    zero_add = {0: np.zeros((2, 1, n_context, model.model.config.d_model))}
    prediction, _ = run_timestral(model, inputs["eval"]["bare"], residual_add=zero_add)
    crosscheck = float(np.max(np.abs(prediction - baseline_predictions["bare"])))
    result["zero_add_crosscheck_max_abs_error"] = crosscheck
    if crosscheck > 1e-4:
        raise RuntimeError(f"zero residual-add crosscheck failed: {crosscheck}")
    save()

    for layer in range(offsets["random"].shape[1]):
        row = {"layer": layer}
        medians = {}
        for arm in ("random", "anti"):
            for control_name, values in (
                ("common", offsets[arm]),
                ("random_control", controls[arm]),
            ):
                addition = {layer: values[:, layer][:, None]}
                prediction = cached_array(
                    cache,
                    f"timestral_{control_name}_{arm}_layer{layer}_16",
                    lambda addition=addition: run_timestral(
                        model, inputs["eval"]["bare"], residual_add=addition
                    )[0],
                )
                errors = nmse_rows(prediction, eval_target)
                key = arm if control_name == "common" else f"{arm}_{control_name}"
                row[key] = stats(errors)
                medians[key] = float(np.median(errors))
        layer_rows.append(row)
        save()
        print(
            f"layer {layer}: random={medians['random']:.6f}, "
            f"anti={medians['anti']:.6f}, "
            f"controls={medians['random_random_control']:.3f}/"
            f"{medians['anti_random_control']:.3f}",
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
