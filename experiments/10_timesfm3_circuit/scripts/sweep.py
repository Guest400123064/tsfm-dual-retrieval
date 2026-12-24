"""Exp 10: causal TimesFM 3.0 retrieval-head discovery and prefix-rescue tests."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch

from retrieval.backends import TIMESFM3_ID, forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH
from retrieval.motifs import motif, partial_cycle, supported_induction_battery
from retrieval.timesfm3_circuit import attention_scores, run_timesfm3

K = 4
LENGTH = 16
N_LAYERS = 20
N_HEADS = 16
HEADS = tuple((layer, head) for layer in range(N_LAYERS) for head in range(N_HEADS))


def nmse_rows(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean((prediction - target) ** 2, axis=1) / np.mean(target**2, axis=1)


def stats(errors: np.ndarray) -> dict[str, float | list[float]]:
    return {
        "median": float(np.median(errors)),
        "q25": float(np.quantile(errors, 0.25)),
        "q75": float(np.quantile(errors, 0.75)),
        "values": np.asarray(errors, dtype=float).tolist(),
    }


def cycle_cases(seeds: range) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_x, base_y, swap_x, swap_y = [], [], [], []
    for seed in seeds:
        context, target = partial_cycle(K, seed, LENGTH)
        replacement = motif("white", np.random.default_rng(seed + 500_000))
        patches = context.reshape(LENGTH, PATCH).copy()
        patches[::K] = replacement
        base_x.append(context)
        base_y.append(target)
        swap_x.append(patches.reshape(-1))
        swap_y.append(replacement)
    return tuple(
        np.stack(values).astype(np.float32)
        for values in (base_x, base_y, swap_x, swap_y)
    )


def nonperiodic_cases(
    seeds: range,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    batteries = [supported_induction_battery(LENGTH, 0, 8, seed) for seed in seeds]
    return tuple(
        np.stack([battery[arm][index] for battery in batteries]).astype(np.float32)
        for arm in ("supported", "supported_successor_swap")
        for index in (0, 1)
    )


def repk1_cases(seeds: range) -> tuple[np.ndarray, np.ndarray]:
    patches = np.stack(
        [motif("white", np.random.default_rng(seed + 700_000)) for seed in seeds]
    )
    return np.tile(patches, (1, LENGTH)).astype(np.float32), patches.astype(np.float32)


def prefix_inputs(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "neg_first":
        prefix = 2.0 * x.mean(axis=1, keepdims=True) - x[:, :PATCH]
    elif kind == "zero":
        prefix = np.zeros((len(x), PATCH), dtype=np.float32)
    else:
        raise ValueError(kind)
    return np.concatenate([prefix, x], axis=1).astype(np.float32)


def provenance() -> dict[str, str]:
    result = {
        "model": TIMESFM3_ID,
        "torch": torch.__version__,
        "timesfm": importlib.metadata.version("timesfm"),
    }
    try:
        from huggingface_hub import scan_cache_dir

        repos = scan_cache_dir().repos
        repo = next(repo for repo in repos if repo.repo_id == TIMESFM3_ID)
        revision = max(repo.revisions, key=lambda item: item.last_modified)
        result["revision"] = revision.commit_hash
    except (ImportError, StopIteration):
        result["revision"] = "unresolved"
    return result


def save(output: Path, result: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-discovery", type=int, default=8)
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("outputs/sweep.json"))
    args = parser.parse_args(argv)
    if min(args.n_discovery, args.n_eval, args.top_k) <= 0 or args.top_k > 16:
        parser.error("seed counts and top-k must be positive; top-k <= 16")

    cache = args.output.parent / "cells"
    cache.mkdir(parents=True, exist_ok=True)
    result = {
        "design": {
            "model": "timesfm3",
            "period": K,
            "length": LENGTH,
            "n_discovery": args.n_discovery,
            "n_eval": args.n_eval,
            "top_k": args.top_k,
            "selection": "minimum median NMSE increase on base and successor swap",
            "patch": "last input patch plus two forecast queries (suffix=3)",
            "provenance": provenance(),
        }
    }
    print("loading TimesFM 3.0", flush=True)
    model = load_model("timesfm3")

    discovery = cycle_cases(range(71_000, 71_000 + args.n_discovery))
    d_base_x, d_base_y, d_swap_x, d_swap_y = discovery
    traced = run_timesfm3(model, d_base_x, trace_attention=True)
    raw_scores = attention_scores(traced.attention, LENGTH, K)
    result["attention"] = {
        name: [
            {"layer": layer, "head": head, "score": float(values[layer, head])}
            for layer, head in HEADS
        ]
        for name, values in raw_scores.items()
    }
    save(args.output, result)
    np.savez_compressed(
        cache / "discovery_attention.npz",
        attention=traced.attention,
        prediction=traced.prediction,
    )
    print("saved attention scores", flush=True)

    d_x = np.concatenate([d_base_x, d_swap_x])
    d_y = np.concatenate([d_base_y, d_swap_y])
    d_clean = cached_array(
        cache,
        "discovery_clean",
        lambda: forecast("timesfm3", model, d_x, batch=len(d_x)),
    )
    d_clean_error = nmse_rows(d_clean, d_y)
    result["discovery_clean"] = {
        "base": stats(d_clean_error[: args.n_discovery]),
        "swap": stats(d_clean_error[args.n_discovery :]),
    }
    if any(result["discovery_clean"][arm]["median"] > 0.05 for arm in ("base", "swap")):
        raise RuntimeError("discovery cycles are not functionally solved")
    screen = []
    for index, (layer, head) in enumerate(HEADS):
        name = f"screen_L{layer:02d}H{head:02d}"
        prediction = cached_array(
            cache,
            name,
            lambda layer=layer, head=head: (
                run_timesfm3(model, d_x, ablate=[(layer, head)]).prediction
            ),
        )
        error = nmse_rows(prediction, d_y)
        delta_base = error[: args.n_discovery] - d_clean_error[: args.n_discovery]
        delta_swap = error[args.n_discovery :] - d_clean_error[args.n_discovery :]
        screen.append(
            {
                "layer": layer,
                "head": head,
                "delta_base": float(np.median(delta_base)),
                "delta_swap": float(np.median(delta_swap)),
                "copy_effect": float(min(np.median(delta_base), np.median(delta_swap))),
            }
        )
        if (index + 1) % 20 == 0:
            print(f"screened {index + 1}/{len(HEADS)} heads", flush=True)
    result["screen"] = screen
    save(args.output, result)

    selected = sorted(screen, key=lambda row: row["copy_effect"], reverse=True)[
        : args.top_k
    ]
    top = [(row["layer"], row["head"]) for row in selected]
    induction = [
        (row["layer"], row["head"])
        for row in sorted(
            result["attention"]["input_successor"],
            key=lambda row: row["score"],
            reverse=True,
        )[: args.top_k]
    ]
    excluded = set(top) | set(induction)
    rng = np.random.default_rng(10)
    controls = []
    for layer, _ in top:
        pool = [
            head
            for head in range(N_HEADS)
            if (layer, head) not in excluded and (layer, head) not in controls
        ]
        controls.append((layer, int(rng.choice(pool))))
    result["selected"] = {
        "top": [list(head) for head in top],
        "induction_attention": [list(head) for head in induction],
        "layer_matched_random_controls": [list(head) for head in controls],
        "discovery_key_heads": {
            "successor": [1, 7],
            "previous_readout": [18, 0],
        },
    }
    save(args.output, result)
    print(
        f"causal-copy {top}; induction-attention {induction}; controls {controls}",
        flush=True,
    )

    evaluation = cycle_cases(range(81_000, 81_000 + args.n_eval))
    e_base_x, e_base_y, e_swap_x, e_swap_y = evaluation
    e_x = np.concatenate([e_base_x, e_swap_x])
    e_clean = cached_array(
        cache,
        f"eval_clean_N{args.n_eval}",
        lambda: forecast("timesfm3", model, e_x, batch=len(e_x)),
    )
    validation: dict[str, object] = {
        "clean": {
            "base": stats(nmse_rows(e_clean[: args.n_eval], e_base_y)),
            "swap": stats(nmse_rows(e_clean[args.n_eval :], e_swap_y)),
        },
        "cross_prediction": {
            "swap_to_base": stats(nmse_rows(e_clean[args.n_eval :], e_base_y)),
            "base_to_swap": stats(nmse_rows(e_clean[: args.n_eval], e_swap_y)),
        },
        "ablation": {},
    }
    intervention_sizes = sorted({1, 2, 4, args.top_k})
    for size in intervention_sizes:
        prediction = cached_array(
            cache,
            f"eval_ablate_top{size}_N{args.n_eval}",
            lambda size=size: run_timesfm3(model, e_x, ablate=top[:size]).prediction,
        )
        validation["ablation"][f"top{size}"] = {
            "base": stats(nmse_rows(prediction[: args.n_eval], e_base_y)),
            "swap": stats(nmse_rows(prediction[args.n_eval :], e_swap_y)),
        }
    control_prediction = cached_array(
        cache,
        f"eval_ablate_controls_N{args.n_eval}",
        lambda: run_timesfm3(model, e_x, ablate=controls).prediction,
    )
    validation["ablation"]["controls"] = {
        "base": stats(nmse_rows(control_prediction[: args.n_eval], e_base_y)),
        "swap": stats(nmse_rows(control_prediction[args.n_eval :], e_swap_y)),
    }
    induction_prediction = run_timesfm3(model, e_x, ablate=induction).prediction
    validation["ablation"]["induction"] = {
        "base": stats(nmse_rows(induction_prediction[: args.n_eval], e_base_y)),
        "swap": stats(nmse_rows(induction_prediction[args.n_eval :], e_swap_y)),
    }

    def capture_eval_heads(x: np.ndarray) -> np.ndarray:
        trace = run_timesfm3(model, x, trace_heads=top + controls)
        return np.stack([trace.head_outputs[head] for head in top + controls])

    eval_traces = {}
    for arm, x in (("base", e_base_x), ("swap", e_swap_x)):
        eval_traces[arm] = cached_array(
            cache,
            f"eval_heads_{arm}_N{args.n_eval}",
            lambda x=x: capture_eval_heads(x),
        )
    for label, heads in (("top", top), ("controls", controls)):
        offset = 0 if label == "top" else len(top)
        source = {
            arm: {
                head: eval_traces[arm][offset + index]
                for index, head in enumerate(heads)
            }
            for arm in ("base", "swap")
        }
        for target_arm, source_arm in (("base", "swap"), ("swap", "base")):
            target_x = e_base_x if target_arm == "base" else e_swap_x
            target_y = e_base_y if target_arm == "base" else e_swap_y
            prediction = run_timesfm3(
                model, target_x, patch=source[source_arm]
            ).prediction
            validation.setdefault("patching", {})[
                f"{label}_{source_arm}_to_{target_arm}"
            ] = stats(nmse_rows(prediction, target_y))
    induction_eval_traces = {
        arm: run_timesfm3(model, x, trace_heads=induction).head_outputs
        for arm, x in (("base", e_base_x), ("swap", e_swap_x))
    }
    for target_arm, source_arm in (("base", "swap"), ("swap", "base")):
        target_x = e_base_x if target_arm == "base" else e_swap_x
        target_y = e_base_y if target_arm == "base" else e_swap_y
        prediction = run_timesfm3(
            model, target_x, patch=induction_eval_traces[source_arm]
        ).prediction
        validation.setdefault("patching", {})[
            f"induction_{source_arm}_to_{target_arm}"
        ] = stats(nmse_rows(prediction, target_y))
    eval_head_sources = {
        arm: {
            head: eval_traces[arm][index] for index, head in enumerate(top + controls)
        }
        for arm in ("base", "swap")
    }
    validation["key_heads"] = {}
    for label, head in {"successor": (1, 7), "previous_readout": (18, 0)}.items():
        prediction = run_timesfm3(model, e_x, ablate=[head]).prediction
        entry: dict[str, object] = {
            "ablation": {
                "base": stats(nmse_rows(prediction[: args.n_eval], e_base_y)),
                "swap": stats(nmse_rows(prediction[args.n_eval :], e_swap_y)),
            },
            "patching": {},
        }
        for target_arm, source_arm in (("base", "swap"), ("swap", "base")):
            target_x = e_base_x if target_arm == "base" else e_swap_x
            target_y = e_base_y if target_arm == "base" else e_swap_y
            prediction = run_timesfm3(
                model, target_x, patch={head: eval_head_sources[source_arm][head]}
            ).prediction
            entry["patching"][f"{source_arm}_to_{target_arm}"] = stats(
                nmse_rows(prediction, target_y)
            )
        validation["key_heads"][label] = entry
    result["heldout_cycle"] = validation
    save(args.output, result)
    print("completed held-out cycle interventions", flush=True)

    n_base_x, n_base_y, n_swap_x, n_swap_y = nonperiodic_cases(
        range(101_000, 101_000 + args.n_eval)
    )
    n_base_trace = run_timesfm3(model, n_base_x, trace_attention=True)
    n_swap_prediction = forecast("timesfm3", model, n_swap_x, batch=args.n_eval)
    nonperiodic: dict[str, object] = {
        "clean": {
            "base": stats(nmse_rows(n_base_trace.prediction, n_base_y)),
            "swap": stats(nmse_rows(n_swap_prediction, n_swap_y)),
        },
        "ablation": {},
        "attention": {},
    }
    for label, heads in (
        ("top", top),
        ("induction", induction),
        ("controls", controls),
    ):
        prediction = run_timesfm3(
            model, np.concatenate([n_base_x, n_swap_x]), ablate=heads
        ).prediction
        nonperiodic["ablation"][label] = {
            "base": stats(nmse_rows(prediction[: args.n_eval], n_base_y)),
            "swap": stats(nmse_rows(prediction[args.n_eval :], n_swap_y)),
        }
        successor_mass = []
        duplicate_mass = []
        for layer, head in heads:
            row = n_base_trace.attention[layer, :, head, LENGTH, :]
            successor_mass.append(float(row[:, [1, 9]].sum(axis=-1).mean()))
            duplicate_mass.append(float(row[:, [0, 8]].sum(axis=-1).mean()))
        successor_score = float(np.mean(successor_mass))
        duplicate_score = float(np.mean(duplicate_mass))
        if not 0.0 <= successor_score <= 1.0 or not 0.0 <= duplicate_score <= 1.0:
            raise RuntimeError("attention mass must be bounded by one")
        nonperiodic["attention"][label] = {
            "forecast_successor": successor_score,
            "forecast_duplicate": duplicate_score,
        }
    result["nonperiodic_transfer"] = nonperiodic
    save(args.output, result)
    print("completed non-periodic transfer control", flush=True)

    r_x, r_y = repk1_cases(range(91_000, 91_000 + args.n_eval))
    r_inputs = {
        "bare": r_x,
        "neg_first": prefix_inputs(r_x, "neg_first"),
        "zero": prefix_inputs(r_x, "zero"),
    }
    rescue: dict[str, object] = {"clean": {}, "ablation": {}}
    rescue_traces = {}
    for arm, x in r_inputs.items():
        trace = run_timesfm3(
            model,
            x,
            trace_attention=True,
            trace_heads=list(dict.fromkeys(top + controls + induction)),
        )
        rescue["clean"][arm] = stats(nmse_rows(trace.prediction, r_y))
        forecast_index = x.shape[1] // PATCH
        entropy = -np.sum(
            trace.attention[:, :, :, forecast_index]
            * np.log(np.maximum(trace.attention[:, :, :, forecast_index], 1e-12)),
            axis=-1,
        )
        rescue.setdefault("attention", {})[arm] = {
            "forecast_entropy": float(entropy.mean()),
            "forecast_previous": float(
                trace.attention[:, :, :, forecast_index, forecast_index - 1].mean()
            ),
            "forecast_first": float(trace.attention[:, :, :, forecast_index, 0].mean()),
        }
        for label, (layer, head) in {
            "successor": (1, 7),
            "previous_readout": (18, 0),
        }.items():
            probabilities = trace.attention[layer, :, head, forecast_index, :]
            head_entropy = -np.sum(
                probabilities * np.log(np.maximum(probabilities, 1e-12)), axis=-1
            )
            rescue.setdefault("key_head_attention", {}).setdefault(label, {})[arm] = {
                "forecast_entropy": float(head_entropy.mean()),
                "forecast_previous": float(probabilities[:, forecast_index - 1].mean()),
                "forecast_first": float(probabilities[:, 0].mean()),
            }
        if arm in ("bare", "neg_first"):
            rescue_traces[arm] = trace
    for size in intervention_sizes:
        prediction = run_timesfm3(
            model, r_inputs["neg_first"], ablate=top[:size]
        ).prediction
        rescue["ablation"][f"top{size}"] = stats(nmse_rows(prediction, r_y))
    prediction = run_timesfm3(model, r_inputs["neg_first"], ablate=controls).prediction
    rescue["ablation"]["controls"] = stats(nmse_rows(prediction, r_y))
    prediction = run_timesfm3(model, r_inputs["neg_first"], ablate=induction).prediction
    rescue["ablation"]["induction"] = stats(nmse_rows(prediction, r_y))
    for label, heads in (
        ("top", top),
        ("induction", induction),
        ("controls", controls),
    ):
        source = {
            arm: {head: trace.head_outputs[head] for head in heads}
            for arm, trace in rescue_traces.items()
        }
        for target_arm, source_arm in (("bare", "neg_first"), ("neg_first", "bare")):
            prediction = run_timesfm3(
                model, r_inputs[target_arm], patch=source[source_arm]
            ).prediction
            rescue.setdefault("patching", {})[
                f"{label}_{source_arm}_to_{target_arm}"
            ] = stats(nmse_rows(prediction, r_y))
    rescue["key_heads"] = {}
    for label, head in {"successor": (1, 7), "previous_readout": (18, 0)}.items():
        prediction = run_timesfm3(
            model, r_inputs["neg_first"], ablate=[head]
        ).prediction
        entry: dict[str, object] = {
            "ablation": stats(nmse_rows(prediction, r_y)),
            "patching": {},
        }
        for target_arm, source_arm in (("bare", "neg_first"), ("neg_first", "bare")):
            prediction = run_timesfm3(
                model,
                r_inputs[target_arm],
                patch={head: rescue_traces[source_arm].head_outputs[head]},
            ).prediction
            entry["patching"][f"{source_arm}_to_{target_arm}"] = stats(
                nmse_rows(prediction, r_y)
            )
        rescue["key_heads"][label] = entry
    result["repk1_rescue"] = rescue
    save(args.output, result)
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
