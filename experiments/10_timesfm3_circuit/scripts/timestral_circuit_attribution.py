"""Attribute Timestral's L3 exit direction to blocks, heads, and MLP neurons."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, provenance, repk1_cases, stats
from timestral_common_direction import run_timestral

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array

LAYERS = tuple(range(4))
TARGET_LAYER = 3


def load_cached(cache: Path, name: str, compute):
    path = cache / f"{name}.npz"
    if path.exists():
        with np.load(path) as cached:
            return {key: cached[key] for key in cached.files}
    arrays = compute()
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / f".{name}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return arrays


def capture_modules(model, x: np.ndarray) -> dict[str, np.ndarray]:
    core = model.model
    transformer = core.transformer
    layers = list(transformer.layers)
    calls = [-1]
    captured: list[dict[str, np.ndarray]] = [{}, {}]
    handles = []

    def start_call(_module, _args):
        calls[0] += 1

    def save(name: str, value):
        if not 0 <= calls[0] < 2:
            raise RuntimeError(f"unexpected Timestral forward call {calls[0]}")
        array = value.detach().float().cpu().numpy()
        captured[calls[0]][name] = array.copy()

    handles.append(transformer.register_forward_pre_hook(start_call))
    for layer_index in LAYERS:
        layer = layers[layer_index]
        handles.append(
            layer.register_forward_pre_hook(
                lambda _module, args, name=f"l{layer_index}_in": save(name, args[0])
            )
        )
        handles.append(
            layer.register_forward_hook(
                lambda _module, _args, output, name=f"l{layer_index}_out": save(
                    name, output
                )
            )
        )
        for attention_index, attention in enumerate(layer.attns):
            prefix = f"l{layer_index}_attn{attention_index}"
            handles.append(
                attention.wO.register_forward_pre_hook(
                    lambda _module, args, name=f"{prefix}_pre": save(name, args[0])
                )
            )
            handles.append(
                attention.wO.register_forward_hook(
                    lambda _module, _args, output, name=f"{prefix}_out": save(
                        name, output
                    )
                )
            )
        handles.append(
            layer.mlp.w3.register_forward_pre_hook(
                lambda _module, args, name=f"l{layer_index}_mlp_pre": save(
                    name, args[0]
                )
            )
        )
        handles.append(
            layer.mlp.w3.register_forward_hook(
                lambda _module, _args, output, name=f"l{layer_index}_mlp_out": save(
                    name, output
                )
            )
        )
    try:
        forecast("timestral", model, x, batch=len(x), horizon=32)
    finally:
        for handle in handles:
            handle.remove()
    if calls[0] != 1 or set(captured[0]) != set(captured[1]):
        raise RuntimeError("expected two complete symmetric Timestral forwards")
    return {
        key: np.stack([captured[0][key], captured[1][key]], axis=0)
        for key in captured[0]
    }


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def aligned(values: np.ndarray, prefix: bool) -> np.ndarray:
    selected = slice(1, 17) if prefix else slice(0, 16)
    return values[:, selected]


def project(values: np.ndarray, readout: np.ndarray) -> np.ndarray:
    return np.einsum("btd,td->bt", values, readout)


def close_error(actual: np.ndarray, reconstructed: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(actual))))
    return float(np.max(np.abs(actual - reconstructed)) / scale)


def concentration(train_delta: np.ndarray, eval_delta: np.ndarray):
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
        coverage = float(np.maximum(selected, 0).sum() / total_positive)
        if to50 is None and coverage >= 0.5:
            to50 = k
        if to80 is None and coverage >= 0.8:
            to80 = k
        rows.append(
            {
                "k": k,
                "eval_net_cumulative": cumulative,
                "eval_net_fraction": cumulative / total_net,
                "eval_positive_coverage": coverage,
            }
        )
    magnitudes = np.sort(np.abs(eval_net))
    gini = float(
        2
        * np.dot(np.arange(1, len(magnitudes) + 1), magnitudes)
        / (len(magnitudes) * magnitudes.sum())
        - (len(magnitudes) + 1) / len(magnitudes)
    )
    return {
        "eval_net": total_net,
        "eval_positive_mass": total_positive,
        "eval_negative_mass": float(np.maximum(-eval_net, 0).sum()),
        "gini_abs_eval_net": gini,
        "neurons_to_50pct_positive": to50,
        "neurons_to_80pct_positive": to80,
        "cumulative": rows,
    }, order


def mlp_offset(model, anti, bare, branch: int, selected: np.ndarray) -> np.ndarray:
    layer = model.model.transformer.layers[TARGET_LAYER]
    weight = layer.mlp.w3.weight.detach().float().cpu().numpy()[:, selected]

    def condition_mean(values, prefix: bool):
        pre = aligned(values["l3_mlp_pre"][branch], prefix)
        return pre[..., selected].mean(axis=0) @ weight.T

    return condition_mean(anti, True) - condition_mean(bare, False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/timestral_circuit_attribution.json"),
    )
    args = parser.parse_args(argv)
    cache = args.output.parent / "timestral_module_cells"
    model = load_model("timestral")
    inputs = {}
    traces = {}
    eval_target = np.empty(0, dtype=np.float32)
    for split, seed in (("train", 91_000), ("eval", 92_000)):
        bare, target = repk1_cases(range(seed, seed + 16))
        if split == "eval":
            eval_target = target
        inputs[split] = {"bare": bare, "anti": prefix_inputs(bare, "neg_first")}
        for arm, x in inputs[split].items():
            name = f"{split}_{arm}"
            traces[name] = load_cached(
                cache,
                f"timestral_components_{name}",
                lambda model=model, x=x: capture_modules(model, x),
            )
            print(f"captured {name}", flush=True)
    layer_list = list(model.model.transformer.layers)
    module_names = []
    for layer_index in LAYERS:
        for attention_index in range(len(layer_list[layer_index].attns)):
            module_names.append(f"l{layer_index}_attn{attention_index}")
        module_names.append(f"l{layer_index}_mlp")
    components = ["input", *module_names]
    result: dict[str, object] = {
        "design": {
            "train_seeds": [91_000, 91_015],
            "eval_seeds": [92_000, 92_015],
            "target_layer": TARGET_LAYER,
            "readout": "unit train anti-bare block3 output, per branch and A position",
            "scope": "input skip plus all attention and MLP outputs in blocks 0..3",
            "provenance": provenance(),
        },
        "reconstruction_max_relative_error": {},
        "modules": {},
    }
    verification = {}
    for split in ("train", "eval"):
        for arm in ("bare", "anti"):
            values = traces[f"{split}_{arm}"]
            blocked = values["l3_out"] - values["l0_in"]
            summed = sum(values[f"{module}_out"] for module in module_names)
            error = close_error(blocked, summed)
            verification[f"{split}_{arm}"] = error
            if error > 1e-5:
                raise RuntimeError(f"block reconstruction failed: {split}_{arm}")
    result["reconstruction_max_relative_error"] = verification

    readout = {}
    branch_totals = {}
    for branch in (0, 1):
        train_delta = aligned(traces["train_anti"]["l3_out"][branch], True) - aligned(
            traces["train_bare"]["l3_out"][branch], False
        )
        readout[branch] = unit(train_delta.mean(axis=0))
        eval_delta = aligned(traces["eval_anti"]["l3_out"][branch], True) - aligned(
            traces["eval_bare"]["l3_out"][branch], False
        )
        branch_totals[branch] = float(project(eval_delta, readout[branch]).sum())
    module_results = {}
    combined_total = sum(branch_totals.values())
    for component in components:
        net_by_branch = {}
        for branch in (0, 1):
            eval_delta = (
                aligned(traces["eval_anti"][f"{component}_out"][branch], True)
                if component != "input"
                else aligned(traces["eval_anti"]["l0_in"][branch], True)
            )
            bare_delta = (
                aligned(traces["eval_bare"][f"{component}_out"][branch], False)
                if component != "input"
                else aligned(traces["eval_bare"]["l0_in"][branch], False)
            )
            net_by_branch[branch] = float(
                project(eval_delta - bare_delta, readout[branch]).sum()
            )
        module_results[component] = {
            "net_plus": net_by_branch[0],
            "net_mirror": net_by_branch[1],
            "net_total": sum(net_by_branch.values()),
            "net_fraction": sum(net_by_branch.values()) / combined_total,
        }
    result["modules"] = module_results
    submodules = module_names
    dominant_module = max(
        submodules, key=lambda name: module_results[name]["net_total"]
    )
    result["dominant_module"] = dominant_module
    delta_reconstruction = 0.0
    for branch in (0, 1):
        actual = aligned(traces["eval_anti"]["l3_out"][branch], True) - aligned(
            traces["eval_bare"]["l3_out"][branch], False
        )
        reconstructed = sum(
            (
                aligned(traces["eval_anti"][f"{component}_out"][branch], True)
                if component != "input"
                else aligned(traces["eval_anti"]["l0_in"][branch], True)
            )
            - (
                aligned(traces["eval_bare"][f"{component}_out"][branch], False)
                if component != "input"
                else aligned(traces["eval_bare"]["l0_in"][branch], False)
            )
            for component in components
        )
        delta_reconstruction = max(
            delta_reconstruction, close_error(actual, reconstructed)
        )
    result["delta_reconstruction_max_relative_error"] = delta_reconstruction
    if delta_reconstruction > 1e-5:
        raise RuntimeError("module differences do not reconstruct the exit residual")

    heads = []
    for module in module_names:
        if "attn" not in module:
            continue
        layer_index = int(module.split("_")[0][1:])
        attention_index = int(module.split("attn")[1])
        attention = layer_list[layer_index].attns[attention_index]
        weight = attention.wO.weight.detach().float().cpu().numpy()
        n_heads = attention.num_heads
        head_dim = attention.head_dim
        branch_train_proj = []
        branch_eval_proj = []
        for branch in (0, 1):
            train_pre_delta = aligned(
                traces["train_anti"][f"{module}_pre"][branch], True
            ) - aligned(traces["train_bare"][f"{module}_pre"][branch], False)
            pre_delta = aligned(
                traces["eval_anti"][f"{module}_pre"][branch], True
            ) - aligned(traces["eval_bare"][f"{module}_pre"][branch], False)
            train_projected = []
            projected = []
            for head in range(n_heads):
                selected = slice(head * head_dim, (head + 1) * head_dim)
                head_weight = weight[:, selected].T
                train_projected.append(
                    project(
                        train_pre_delta[..., selected] @ head_weight,
                        readout[branch],
                    )
                )
                projected.append(
                    project(pre_delta[..., selected] @ head_weight, readout[branch])
                )
            branch_train_proj.append(train_projected)
            branch_eval_proj.append(projected)
            actual_output = project(
                aligned(traces["eval_anti"][f"{module}_out"][branch], True)
                - aligned(traces["eval_bare"][f"{module}_out"][branch], False),
                readout[branch],
            )
            output_error = close_error(actual_output, np.sum(projected, axis=0))
            if output_error > 1e-5:
                raise RuntimeError(
                    f"head accounting failed for {module}: {output_error}"
                )
        for head in range(n_heads):
            train_total = float(
                branch_train_proj[0][head].sum() + branch_train_proj[1][head].sum()
            )
            eval_total = float(
                branch_eval_proj[0][head].sum() + branch_eval_proj[1][head].sum()
            )
            heads.append(
                {
                    "module": module,
                    "layer": layer_index,
                    "attention": attention_index,
                    "head": head,
                    "train_net_total": train_total,
                    "eval_net_total": eval_total,
                    "net_fraction": eval_total / combined_total,
                }
            )
    heads.sort(key=lambda row: row["train_net_total"], reverse=True)
    result["heads"] = heads

    mlps = {}
    mlp_orders = {}
    for layer_index in LAYERS:
        module = f"l{layer_index}_mlp"
        weight = layer_list[layer_index].mlp.w3.weight.detach().float().cpu().numpy()
        train_deltas = []
        eval_deltas = []
        for branch in (0, 1):
            train_delta = aligned(
                traces["train_anti"][f"{module}_pre"][branch], True
            ) - aligned(traces["train_bare"][f"{module}_pre"][branch], False)
            eval_delta = aligned(
                traces["eval_anti"][f"{module}_pre"][branch], True
            ) - aligned(traces["eval_bare"][f"{module}_pre"][branch], False)
            projected_weight = np.einsum("ok,to->tk", weight, readout[branch])
            train_deltas.append(train_delta * projected_weight[None])
            eval_deltas.append(eval_delta * projected_weight[None])
            actual_output = project(
                aligned(traces["eval_anti"][f"{module}_out"][branch], True)
                - aligned(traces["eval_bare"][f"{module}_out"][branch], False),
                readout[branch],
            )
            error = close_error(
                actual_output,
                (eval_delta * projected_weight[None]).sum(axis=-1),
            )
            if error > 1e-5:
                raise RuntimeError(f"neuron accounting failed for {module}: {error}")
        train_neurons = np.sum(train_deltas, axis=0)
        eval_neurons = np.sum(eval_deltas, axis=0)
        metrics, order = concentration(train_neurons, eval_neurons)
        metrics["top50"] = [
            {
                "neuron": int(neuron),
                "train_net": float(train_neurons.sum(axis=(0, 1))[neuron]),
                "eval_net": float(eval_neurons.sum(axis=(0, 1))[neuron]),
            }
            for neuron in order[:50]
        ]
        mlps[module] = metrics
        mlp_orders[module] = order
    result["mlp_neurons"] = mlps

    hidden = len(mlp_orders["l3_mlp"])
    order = mlp_orders["l3_mlp"]
    full_offsets = np.stack(
        [
            mlp_offset(
                model,
                traces["train_anti"],
                traces["train_bare"],
                branch,
                np.arange(hidden),
            )
            for branch in (0, 1)
        ],
        axis=0,
    )
    expected = np.stack(
        [
            aligned(traces["train_anti"]["l3_mlp_out"][branch], True).mean(axis=0)
            - aligned(traces["train_bare"]["l3_mlp_out"][branch], False).mean(axis=0)
            for branch in (0, 1)
        ],
        axis=0,
    )
    offset_error = close_error(expected, full_offsets)
    result["neuron_offset_accounting_error"] = offset_error
    if offset_error > 1e-5:
        raise RuntimeError(f"L3 MLP neuron offset failed: {offset_error}")
    rng = np.random.default_rng(202_612_24)
    intervention_rows = []
    for k in (5, 10, 50, 100, 500, hidden):
        row: dict[str, object] = {"k": k}
        selected_rows = []
        for label, selected in (
            ("selected", order[:k]),
            *(
                [("random_control", rng.choice(hidden, size=k, replace=False))]
                if k < hidden
                else []
            ),
        ):
            offsets = np.stack(
                [
                    mlp_offset(
                        model,
                        traces["train_anti"],
                        traces["train_bare"],
                        branch,
                        selected,
                    )
                    for branch in (0, 1)
                ],
                axis=0,
            )[:, None]
            prediction = cached_array(
                cache,
                f"timestral_l3_mlp_{label}_{k}",
                lambda offsets=offsets: run_timestral(
                    model,
                    inputs["eval"]["bare"],
                    residual_add={TARGET_LAYER: offsets},
                )[0],
            )
            errors = nmse_rows(prediction, eval_target)
            row[label] = stats(errors)
            selected_rows.append((label, float(np.median(errors))))
        intervention_rows.append(row)
        values = ", ".join(f"{label}={value:.6f}" for label, value in selected_rows)
        print(f"L3 MLP neurons k={k}: {values}", flush=True)
    result["neuron_interventions"] = intervention_rows
    baseline_prediction = cached_array(
        cache,
        "timestral_l3_mlp_eval_bare_prediction",
        lambda: forecast(
            "timestral", model, inputs["eval"]["bare"], batch=16, horizon=32
        ),
    )
    result["eval_baseline"] = stats(nmse_rows(baseline_prediction, eval_target))
    anti_prediction = cached_array(
        cache,
        "timestral_l3_mlp_eval_anti_prediction",
        lambda: forecast(
            "timestral", model, inputs["eval"]["anti"], batch=16, horizon=32
        ),
    )
    result["anti_baseline"] = stats(nmse_rows(anti_prediction, eval_target))
    weight = (
        model.model.transformer.layers[TARGET_LAYER]
        .mlp.w3.weight.detach()
        .float()
        .cpu()
        .numpy()
    )
    n_anti_context = inputs["eval"]["anti"].shape[1] // model.model.config.patch_size
    rng_ablation = np.random.default_rng(202_612_25)
    ablation_rows = []
    for k in (5, 10, 50, 100, hidden):
        row: dict[str, object] = {"k": k}
        medians = {}
        for label, selected in (
            ("selected", order[:k]),
            *(
                [("random_control", rng_ablation.choice(hidden, size=k, replace=False))]
                if k < hidden
                else []
            ),
        ):
            removal = []
            for branch in (0, 1):
                contribution = (
                    aligned(
                        traces["eval_anti"][f"l{TARGET_LAYER}_mlp_pre"][branch], True
                    )[..., selected]
                    @ weight[:, selected].T
                )
                padded = np.zeros(
                    (len(contribution), n_anti_context, contribution.shape[-1]),
                    dtype=np.float32,
                )
                padded[:, 1 : 1 + contribution.shape[1]] = contribution
                removal.append(padded)
            removal_stack = np.stack(removal, axis=0)
            prediction = cached_array(
                cache,
                f"timestral_l3_mlp_remove_{label}_{k}",
                lambda values=removal_stack: run_timestral(
                    model,
                    inputs["eval"]["anti"],
                    residual_add={TARGET_LAYER: -values},
                )[0],
            )
            errors = nmse_rows(prediction, eval_target)
            row[label] = stats(errors)
            medians[label] = float(np.median(errors))
        ablation_rows.append(row)
        random_median = medians.get("random_control", float("nan"))
        print(
            f"L3 MLP remove k={k}: selected="
            f"{medians['selected']:.6f}, random={random_median:.6f}",
            flush=True,
        )
    result["ablation_interventions"] = ablation_rows
    module_ablation = []
    for module in module_names:
        layer_index = int(module.split("_")[0][1:])
        layer = layer_list[layer_index]
        if "attn" in module:
            attention_index = int(module.split("attn")[1])
            weight = (
                layer.attns[attention_index].wO.weight.detach().float().cpu().numpy()
            )
            pre_key = f"{module}_pre"
        else:
            weight = layer.mlp.w3.weight.detach().float().cpu().numpy()
            pre_key = f"l{layer_index}_mlp_pre"
        removal = []
        for branch in (0, 1):
            contribution = (
                aligned(traces["eval_anti"][pre_key][branch], True) @ weight.T
            )
            padded = np.zeros(
                (len(contribution), n_anti_context, contribution.shape[-1]),
                dtype=np.float32,
            )
            padded[:, 1 : 1 + contribution.shape[1]] = contribution
            removal.append(padded)
        removal_stack = np.stack(removal, axis=0)
        prediction = cached_array(
            cache,
            f"timestral_remove_module_{module}",
            lambda values=removal_stack, layer_index=layer_index: run_timestral(
                model,
                inputs["eval"]["anti"],
                residual_add={layer_index: -values},
            )[0],
        )
        errors = nmse_rows(prediction, eval_target)
        median = float(np.median(errors))
        module_ablation.append(
            {
                "module": module,
                "median": median,
                "stats": stats(errors),
            }
        )
        print(f"remove {module}: {median:.6f}", flush=True)
    result["module_ablation"] = module_ablation
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, values in module_results.items():
        print(
            f"{name}: net={values['net_total']:.1f}, "
            f"fraction={values['net_fraction']:.4f}"
        )
    print(f"dominant module: {dominant_module}", flush=True)
    top_head = heads[0]
    print(
        f"top head: {top_head['module']} h{top_head['head']} "
        f"fraction={top_head['net_fraction']:.4f}",
        flush=True,
    )
    for name, values in mlps.items():
        coverage = values["cumulative"][2]["eval_positive_coverage"]
        print(
            f"{name}: 50/80% neurons="
            f"{values['neurons_to_50pct_positive']}/"
            f"{values['neurons_to_80pct_positive']}, top10={coverage:.3f}",
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
