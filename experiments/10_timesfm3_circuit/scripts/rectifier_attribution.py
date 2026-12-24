"""Attribute the held-out L1 anti-prefix exit projection to TimesFM submodules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, provenance, repk1_cases, stats

from retrieval.backends import load_model
from retrieval.checkpoint import cached_array
from retrieval.timesfm3_circuit import rms_norm_linear_contributions, run_timesfm3

LAYERS = (0, 1)
FIELDS = ["input"]
for layer in LAYERS:
    for module in ("seq", "var", "ff"):
        FIELDS.extend(
            [f"l{layer}_{module}_pre", f"l{layer}_{module}_raw", f"l{layer}_{module}"]
        )
    FIELDS.append(f"l{layer}_out")
COMPONENTS = ["input"] + [
    f"l{layer}_{module}" for layer in LAYERS for module in ("seq", "var", "ff")
]


def capture(model, x: np.ndarray) -> np.ndarray:
    captured = {}
    handles = []
    core = model.model
    layers = core.transformer_stack.layers
    batch = len(x)

    def save(name, value, variate=False):
        array = value.detach().float().cpu().numpy()
        if variate:
            array = array.reshape(batch, -1, array.shape[-1])
        elif array.ndim == 4:
            array = array[:, 0]
        captured[name] = array.copy()

    def output_hook(name, variate=False):
        return lambda _module, _args, output: save(name, output, variate)

    def input_hook(name, variate=False):
        return lambda _module, args: save(name, args[0], variate)

    handles.append(
        core.transformer_stack.register_forward_pre_hook(input_hook("input"))
    )
    for index in LAYERS:
        layer = layers[index]
        for module, attention in (("seq", layer.seq_attn), ("var", layer.var_attn)):
            variate = module == "var"
            handles.append(
                attention.out_proj.register_forward_pre_hook(
                    input_hook(f"l{index}_{module}_pre", variate)
                )
            )
            handles.append(
                attention.out_proj.register_forward_hook(
                    output_hook(f"l{index}_{module}_raw", variate)
                )
            )
            norm = getattr(layer, f"post_{module}_attn_ln")
            handles.append(
                norm.register_forward_hook(output_hook(f"l{index}_{module}"))
            )
        handles.append(
            layer.ff1.register_forward_pre_hook(input_hook(f"l{index}_ff_pre"))
        )
        handles.append(layer.ff1.register_forward_hook(output_hook(f"l{index}_ff_raw")))
        handles.append(
            layer.post_ff_ln.register_forward_hook(output_hook(f"l{index}_ff"))
        )
        handles.append(
            layer.register_forward_hook(
                lambda _module, _args, output, index=index: save(
                    f"l{index}_out", output[0]
                )
            )
        )
    try:
        run_timesfm3(model, x)
    finally:
        for handle in handles:
            handle.remove()
    missing = set(FIELDS) - captured.keys()
    if missing:
        raise RuntimeError(f"missing rectifier traces: {sorted(missing)}")
    return np.stack([captured[name] for name in FIELDS])


def aligned(trace: np.ndarray, prefix: bool) -> dict[str, np.ndarray]:
    values = dict(zip(FIELDS, trace, strict=True))
    return {
        name: value[:, 1:17] if prefix else value[:, :16]
        for name, value in values.items()
    }


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def project(x: np.ndarray, readout: np.ndarray) -> np.ndarray:
    return np.einsum("btd,td->bt", x, readout)


def summary(values: np.ndarray, total: float) -> dict[str, object]:
    net = float(values.sum())
    return {
        "net_projection": net,
        "net_fraction": net / total,
        "positive_mass": float(np.maximum(values, 0).sum()),
        "negative_mass": float(np.maximum(-values, 0).sum()),
        "positive_fraction": float(np.mean(values > 0)),
        "per_position_net": values.sum(axis=0).tolist(),
    }


def ffn_delta(model, anti, bare, layer_index, readout):
    layer = model.model.transformer_stack.layers[layer_index]
    if layer.ff1.bias is not None:
        raise RuntimeError("neuron accounting assumes a bias-free output projection")
    weight = layer.ff1.weight.detach().float().cpu().numpy()
    norm = layer.post_ff_ln
    norm_weight = norm.weight.detach().float().cpu().numpy()
    contributions = {}
    errors = {}
    for arm, values in (("anti", anti), ("bare", bare)):
        pre = values[f"l{layer_index}_ff_pre"]
        raw = values[f"l{layer_index}_ff_raw"]
        reconstructed = np.einsum("bti,oi->bto", pre, weight)
        errors[f"{arm}_linear_max_abs_error"] = float(
            np.max(np.abs(reconstructed - raw))
        )
        contributions[arm] = rms_norm_linear_contributions(
            pre, raw, weight, norm_weight, readout, norm.eps
        )
    delta = contributions["anti"] - contributions["bare"]
    direct = project(anti[f"l{layer_index}_ff"] - bare[f"l{layer_index}_ff"], readout)
    errors["projection_max_abs_error"] = float(
        np.max(np.abs(delta.sum(axis=-1) - direct))
    )
    return delta, errors


def concentration(train_delta, eval_delta) -> dict[str, object]:
    train_net = train_delta.sum(axis=(0, 1))
    eval_net = eval_delta.sum(axis=(0, 1))
    order = np.argsort(-train_net)
    total_net = float(eval_net.sum())
    total_positive = float(np.maximum(eval_net, 0).sum())
    rows = []
    to50 = to80 = None
    for k in (1, 5, 10, 20, 50, 100, 200, 500, len(order)):
        selected = eval_net[order[:k]]
        cumulative = float(selected.sum())
        positive_coverage = float(np.maximum(selected, 0).sum() / total_positive)
        if to50 is None and positive_coverage >= 0.5:
            to50 = k
        if to80 is None and positive_coverage >= 0.8:
            to80 = k
        rows.append(
            {
                "k": k,
                "eval_net_cumulative": cumulative,
                "eval_net_fraction": cumulative / total_net,
                "eval_positive_coverage": positive_coverage,
            }
        )
    magnitudes = np.sort(np.abs(eval_net))
    gini = float(
        2
        * np.dot(np.arange(1, len(magnitudes) + 1), magnitudes)
        / (len(magnitudes) * magnitudes.sum())
        - (len(magnitudes) + 1) / len(magnitudes)
    )
    per_sample = eval_delta.sum(axis=1)
    top = []
    for neuron in order[:50]:
        top.append(
            {
                "neuron": int(neuron),
                "train_net": float(train_net[neuron]),
                "eval_net": float(eval_net[neuron]),
                "eval_sample_positive_fraction": float(
                    np.mean(per_sample[:, neuron] > 0)
                ),
            }
        )
    return {
        "eval_net": total_net,
        "eval_positive_mass": total_positive,
        "eval_negative_mass": float(np.maximum(-eval_net, 0).sum()),
        "gini_abs_eval_net": gini,
        "neurons_to_50pct_positive": to50,
        "neurons_to_80pct_positive": to80,
        "cumulative": rows,
        "top50": top,
    }


def neuron_offset(model, anti, bare, layer_index, selected):
    layer = model.model.transformer_stack.layers[layer_index]
    weight = layer.ff1.weight.detach().float().cpu().numpy()[:, selected]
    norm = layer.post_ff_ln
    norm_weight = norm.weight.detach().float().cpu().numpy()

    def condition_mean(values):
        pre = values[f"l{layer_index}_ff_pre"][..., selected]
        raw = values[f"l{layer_index}_ff_raw"]
        epsilon = np.finfo(raw.dtype).eps if norm.eps is None else norm.eps
        scale = 1.0 / np.sqrt(np.mean(raw**2, axis=-1, keepdims=True) + epsilon)
        activity = np.mean(pre * scale, axis=0)
        return activity @ (weight * norm_weight[:, None]).T

    return condition_mean(anti) - condition_mean(bare)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-train", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/rectifier_attribution.json")
    )
    args = parser.parse_args(argv)
    if args.n_train < 2 or args.n_eval <= 0:
        parser.error("need at least two training rows and one evaluation row")
    if (args.n_train, args.n_eval) != (16, 16):
        parser.error("the frozen readout alignment requires 16 train/eval rows")
    cache = args.output.parent / "rectifier_cells"
    model = load_model("timesfm3")
    traces = {}
    inputs = {}
    eval_target = np.empty(0, dtype=np.float32)
    for split, seed in (("train", 91_000), ("eval", 92_000)):
        bare, target = repk1_cases(range(seed, seed + 16))
        if split == "eval":
            eval_target = target
        anti = prefix_inputs(bare, "neg_first")
        for arm, x in (("bare", bare), ("anti", anti)):
            name = f"{split}_{arm}"
            inputs[name] = x
            traces[name] = cached_array(
                cache,
                f"rectifier_{name}_16",
                lambda model=model, x=x: capture(model, x),
            )
            print(f"captured {name}", flush=True)
    aligned_traces = {
        name: aligned(trace, name.endswith("anti")) for name, trace in traces.items()
    }
    train_delta = (
        aligned_traces["train_anti"]["l1_out"] - aligned_traces["train_bare"]["l1_out"]
    )
    readout = unit(train_delta.mean(axis=0))
    eval_delta = (
        aligned_traces["eval_anti"]["l1_out"] - aligned_traces["eval_bare"]["l1_out"]
    )
    total_projection = project(eval_delta, readout)
    total = float(total_projection.sum())
    component_results: dict[str, dict[str, object]] = {}
    result = {
        "design": {
            "train_seeds": [91_000, 91_015],
            "eval_seeds": [92_000, 92_015],
            "readout": "unit mean train anti-bare residual at L1, per A position",
            "components": "input skip plus post-norm seq/var/FF outputs from L0/L1",
            "provenance": provenance(),
        },
        "decomposition_max_abs_error": {},
        "total_projection": summary(total_projection, total),
        "components": component_results,
    }
    for split in ("train", "eval"):
        for arm in ("bare", "anti"):
            values = aligned_traces[f"{split}_{arm}"]
            reconstruction = np.sum([values[name] for name in COMPONENTS], axis=0)
            error = float(np.max(np.abs(reconstruction - values["l1_out"])))
            result["decomposition_max_abs_error"][f"{split}_{arm}"] = error
            if error > 1e-4:
                raise RuntimeError(f"residual decomposition failed for {split}_{arm}")
    net_projections = {}
    for name in COMPONENTS:
        delta = aligned_traces["eval_anti"][name] - aligned_traces["eval_bare"][name]
        projection = project(delta, readout)
        component_results[name] = summary(projection, total)
        net_projections[name] = float(projection.sum())
    delta_sum = sum(
        aligned_traces["eval_anti"][name] - aligned_traces["eval_bare"][name]
        for name in COMPONENTS
    )
    difference_error = float(np.max(np.abs(delta_sum - eval_delta)))
    result["decomposition_max_abs_error"]["eval_difference"] = difference_error
    if difference_error > 1e-4:
        raise RuntimeError(
            "module differences do not reconstruct the residual difference"
        )
    submodule_names = [name for name in COMPONENTS if name != "input"]
    result["dominant_submodule"] = max(submodule_names, key=net_projections.__getitem__)
    ffn_results = {}
    ffn_errors = {}
    ffn_train: dict[str, np.ndarray] = {}
    for layer_index in LAYERS:
        train_neurons, train_errors = ffn_delta(
            model,
            aligned_traces["train_anti"],
            aligned_traces["train_bare"],
            layer_index,
            readout,
        )
        eval_neurons, eval_errors = ffn_delta(
            model,
            aligned_traces["eval_anti"],
            aligned_traces["eval_bare"],
            layer_index,
            readout,
        )
        name = f"l{layer_index}_ff"
        ffn_errors[name] = {"train": train_errors, "eval": eval_errors}
        projection_error = max(
            errors["projection_max_abs_error"] for errors in (train_errors, eval_errors)
        )
        if projection_error > 1e-4:
            raise RuntimeError(
                f"FFN neuron accounting failed for {name}: "
                f"train={train_errors}, eval={eval_errors}"
            )
        ffn_results[name] = concentration(train_neurons, eval_neurons)
        ffn_train[name] = train_neurons
    result["ffn"] = ffn_results
    result["ffn_accounting_errors"] = ffn_errors

    layer_index = 1
    hidden = ffn_train["l1_ff"].shape[-1]
    order = np.argsort(-ffn_train["l1_ff"].sum(axis=(0, 1)))
    full_offset = neuron_offset(
        model,
        aligned_traces["train_anti"],
        aligned_traces["train_bare"],
        layer_index,
        np.arange(hidden),
    )
    expected = aligned_traces["train_anti"][f"l{layer_index}_ff"].mean(
        axis=0
    ) - aligned_traces["train_bare"][f"l{layer_index}_ff"].mean(axis=0)
    offset_error = float(np.max(np.abs(full_offset - expected)))
    result["neuron_offset_accounting_error"] = offset_error
    if offset_error > 1e-4:
        raise RuntimeError(f"all-neuron offset failed: {offset_error}")
    rng = np.random.default_rng(202_612_24)
    intervention_rows = []
    for k in (10, 50, 100, 500, hidden):
        selected = order[:k]
        offset = neuron_offset(
            model,
            aligned_traces["train_anti"],
            aligned_traces["train_bare"],
            layer_index,
            selected,
        )
        row: dict[str, object] = {"k": k}

        def predict(values):
            return run_timesfm3(
                model,
                inputs["eval_bare"],
                residual_add={layer_index: values[None]},
                residual_region="context",
            ).prediction

        prediction = cached_array(
            cache, f"rectifier_l1_top_{k}", lambda values=offset: predict(values)
        )
        selected_errors = nmse_rows(prediction, eval_target)
        row["selected"] = stats(selected_errors)
        if k < hidden:
            random_selected = rng.choice(hidden, size=k, replace=False)
            random_offset = neuron_offset(
                model,
                aligned_traces["train_anti"],
                aligned_traces["train_bare"],
                layer_index,
                random_selected,
            )
            prediction = cached_array(
                cache,
                f"rectifier_l1_random_{k}",
                lambda values=random_offset: predict(values),
            )
            row["random_control"] = stats(nmse_rows(prediction, eval_target))
        intervention_rows.append(row)
        print(
            f"L1 neurons k={k}: selected={np.median(selected_errors):.6f}",
            flush=True,
        )
    result["neuron_interventions"] = intervention_rows
    baseline_prediction = cached_array(
        cache,
        "rectifier_eval_bare_prediction",
        lambda: run_timesfm3(model, inputs["eval_bare"]).prediction,
    )
    result["eval_baseline"] = stats(nmse_rows(baseline_prediction, eval_target))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, values in result["components"].items():
        print(f"{name}: net={values['net_projection']:.6f}", flush=True)
    print(f"dominant: {result['dominant_submodule']}", flush=True)
    for name, values in ffn_results.items():
        print(
            f"{name}: neurons to 50/80% positive="
            f"{values['neurons_to_50pct_positive']}/{values['neurons_to_80pct_positive']}",
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
