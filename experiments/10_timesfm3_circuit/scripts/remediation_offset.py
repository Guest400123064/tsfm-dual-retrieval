"""Transfer common random/anti-prefix residual offsets to held-out bare inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, provenance, repk1_cases, stats

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH
from retrieval.motifs import motif
from retrieval.timesfm3_circuit import run_timesfm3


def cases(seed: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bare, target = repk1_cases(range(seed, seed + n))
    random_prefix = np.stack(
        [
            motif("white", np.random.default_rng(s + 800_000))
            for s in range(seed, seed + n)
        ]
    )
    random = np.concatenate([random_prefix, bare], axis=1).astype(np.float32)
    return bare, random, target


def trace(model, x: np.ndarray, cache: Path, name: str):
    def compute() -> np.ndarray:
        result = run_timesfm3(model, x, trace_residuals=True)
        assert result.residuals is not None
        cached_array(cache, f"{name}_prediction", lambda: result.prediction)
        return result.residuals

    residuals = cached_array(cache, f"{name}_residuals", compute)
    prediction = cached_array(
        cache,
        f"{name}_prediction",
        lambda: run_timesfm3(model, x).prediction,
    )
    return residuals, prediction


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def direction_metrics(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    directions = unit(delta)
    summed = directions.sum(axis=1)
    batch = delta.shape[1]
    pairwise = (np.sum(summed**2, axis=-1) - batch) / (batch * (batch - 1))
    common = delta.mean(axis=1)
    energy = np.sum(common**2, axis=-1) / np.maximum(
        np.mean(np.sum(delta**2, axis=-1), axis=1), 1e-30
    )
    return pairwise, energy


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-train", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/remediation_offset.json")
    )
    args = parser.parse_args(argv)
    if args.n_train < 2 or args.n_eval <= 0:
        parser.error("need at least two training rows and one evaluation row")
    cache = args.output.parent / "offset_cells"
    result: dict[str, object] = {
        "design": {
            "n_train": args.n_train,
            "n_eval": args.n_eval,
            "train_seeds": [91_000, 91_000 + args.n_train - 1],
            "eval_seeds": [92_000, 92_000 + args.n_eval - 1],
            "offset": (
                "mean(random/anti residual - aligned bare residual) on training A"
            ),
            "intervention": "add one layer's offset at every context position",
            "random_layer5_scales": [0.5, 1.0, 2.0, 4.0],
            "anti_magnitude_control": (
                "random-derived common direction rescaled per cell to anti offset RMS"
            ),
            "random_control": (
                "fixed Gaussian directions matched per cell to offset RMS"
            ),
            "provenance": provenance(),
        },
        "layers": [],
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    print("loading TimesFM 3.0", flush=True)
    model = load_model("timesfm3")
    train_bare, train_random, _ = cases(91_000, args.n_train)
    eval_bare, eval_random, target = cases(92_000, args.n_eval)
    train_anti = prefix_inputs(train_bare, "neg_first")
    eval_anti = prefix_inputs(eval_bare, "neg_first")
    train_bare_r, _ = trace(model, train_bare, cache, f"train_bare_{args.n_train}")
    train_random_r, _ = trace(
        model, train_random, cache, f"train_random_{args.n_train}"
    )
    train_anti_r, _ = trace(model, train_anti, cache, f"train_anti_{args.n_train}")
    eval_bare_r, eval_bare_prediction = trace(
        model, eval_bare, cache, f"eval_bare_{args.n_eval}"
    )
    eval_random_r, eval_random_prediction = trace(
        model, eval_random, cache, f"eval_random_{args.n_eval}"
    )
    eval_anti_r, eval_anti_prediction = trace(
        model, eval_anti, cache, f"eval_anti_{args.n_eval}"
    )
    trace_crosscheck = {}
    for name, x, prediction in (
        ("bare", eval_bare, eval_bare_prediction),
        ("random", eval_random, eval_random_prediction),
        ("anti", eval_anti, eval_anti_prediction),
    ):
        official = forecast("timesfm3", model, x, batch=args.n_eval)
        max_abs_error = float(np.max(np.abs(prediction - official)))
        if max_abs_error > 1e-4:
            raise RuntimeError(f"{name} trace/official mismatch: {max_abs_error}")
        trace_crosscheck[name] = {"max_abs_error": max_abs_error}
    result["trace_crosscheck"] = trace_crosscheck
    n_a = eval_bare.shape[1] // PATCH
    offsets = {}
    controls = {}
    rng = np.random.default_rng(202_612)
    for arm, train_prefix_r, eval_prefix_r in (
        ("random", train_random_r, eval_random_r),
        ("anti", train_anti_r, eval_anti_r),
    ):
        train_delta = train_prefix_r[:, :, 1 : n_a + 1] - train_bare_r[:, :, :n_a]
        eval_delta = eval_prefix_r[:, :, 1 : n_a + 1] - eval_bare_r[:, :, :n_a]
        offset = train_delta.mean(axis=1)
        pairwise, energy = direction_metrics(train_delta)
        eval_alignment = np.sum(unit(eval_delta) * unit(offset)[:, None], axis=-1).mean(
            axis=1
        )
        control = rng.normal(size=offset.shape)
        control *= np.sqrt(
            np.mean(offset**2, axis=-1, keepdims=True)
            / np.maximum(np.mean(control**2, axis=-1, keepdims=True), 1e-30)
        )
        key = "" if arm == "random" else "anti_"
        result[f"{key}directions"] = {
            "train_pairwise_cosine": pairwise.tolist(),
            "train_common_energy": energy.tolist(),
            "train_offset_rms": np.sqrt(np.mean(offset**2, axis=-1)).tolist(),
            "eval_to_train_offset_cosine": eval_alignment.tolist(),
        }
        offsets[arm] = offset
        controls[arm] = control
    result["baseline"] = {
        "bare": stats(nmse_rows(eval_bare_prediction, target)),
        "random": stats(nmse_rows(eval_random_prediction, target)),
        "anti": stats(nmse_rows(eval_anti_prediction, target)),
    }
    result["random_to_anti_offset_cosine"] = np.sum(
        unit(offsets["random"]) * unit(offsets["anti"]), axis=-1
    ).tolist()
    random_at_anti_rms = offsets["random"] * np.sqrt(
        np.mean(offsets["anti"] ** 2, axis=-1, keepdims=True)
        / np.maximum(np.mean(offsets["random"] ** 2, axis=-1, keepdims=True), 1e-30)
    )
    save()

    for arm in ("random", "anti"):
        key = "" if arm == "random" else "anti_"
        rows_key = "layers" if arm == "random" else "anti_layers"
        rows: list[dict[str, object]] = []
        result[rows_key] = rows
        for layer in range(offsets[arm].shape[0]):
            row: dict[str, object] = {"layer": layer}
            medians: dict[str, float] = {}
            interventions = [
                ("common", offsets[arm]),
                ("random_control", controls[arm]),
            ]
            if arm == "anti":
                interventions.append(("random_common_anti_rms", random_at_anti_rms))
            for name, values in interventions:
                prediction = cached_array(
                    cache,
                    f"offset_{key}{name}_{layer}_{args.n_train}_{args.n_eval}",
                    lambda layer=layer, values=values: (
                        run_timesfm3(
                            model,
                            eval_bare,
                            residual_add={layer: values[layer][None]},
                            residual_region="context",
                        ).prediction
                    ),
                )
                errors = nmse_rows(prediction, target)
                row[name] = stats(errors)
                medians[name] = float(np.median(errors))
            rows.append(row)
            save()
            print(
                f"{arm} layer {layer}: common={medians['common']:.6f}, "
                f"random={medians['random_control']:.6f}",
                flush=True,
            )

    strength_rows: list[dict[str, object]] = []
    result["random_layer5_strengths"] = strength_rows
    for scale in (0.5, 1.0, 2.0, 4.0):
        tag = str(scale).replace(".", "p")
        prediction = cached_array(
            cache,
            f"offset_common_layer5_scale_{tag}_{args.n_train}_{args.n_eval}",
            lambda scale=scale: (
                run_timesfm3(
                    model,
                    eval_bare,
                    residual_add={5: (scale * offsets["random"][5])[None]},
                    residual_region="context",
                ).prediction
            ),
        )
        errors = nmse_rows(prediction, target)
        strength_rows.append({"scale": scale, "common": stats(errors)})
        save()
        print(
            f"random layer 5 scale {scale}: {np.median(errors):.6f}",
            flush=True,
        )
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
