"""Test pooled common-direction generalization across held-out A positions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sweep import nmse_rows, prefix_inputs, random_prefix_cases, stats
from timestral_common_direction import aligned_branch, run_timestral

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array, load_arrays
from retrieval.data import PATCH
from retrieval.geometry import pooled_direction_offsets, unit
from retrieval.io import read_json, write_json
from retrieval.timesfm3_circuit import run_timesfm3

N_POSITIONS = 16
N_EVAL = 16


def intervention_vectors(offset: np.ndarray) -> dict[str, np.ndarray]:
    return {"position_specific": offset, **pooled_direction_offsets(offset)}


def geometry_record(
    train_delta: np.ndarray, eval_delta: np.ndarray
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    offset = train_delta.mean(axis=0)
    pooled = offset.mean(axis=0)
    alignment = np.sum(unit(eval_delta) * unit(pooled), axis=-1)
    record = {
        "global_offset_rms": float(np.sqrt(np.mean(pooled**2))),
        "position_rms": np.sqrt(np.mean(offset**2, axis=-1)).tolist(),
        "eval_to_global_cosine": [stats(row) for row in alignment.T],
    }
    return record, intervention_vectors(offset)


def evaluate_positions(
    model_name: str,
    record: dict[str, object],
    inputs: dict[str, np.ndarray],
    target: np.ndarray,
    cache: Path,
    forecast_arm,
    inject,
    save,
) -> None:
    record["baselines"] = []
    for arm in ("random", "anti"):
        record["arms"][arm]["positions"] = []
    for position in range(1, N_POSITIONS + 1):
        bare = inputs["bare"][:, : position * PATCH]
        baseline = {"position": position}
        for arm in ("bare", "random", "anti"):
            x = inputs[arm][:, : (position + (arm != "bare")) * PATCH]
            prediction = cached_array(
                cache,
                f"{model_name}_{arm}_{position}",
                lambda arm=arm, x=x: forecast_arm(arm, x),
            )
            baseline[arm] = stats(nmse_rows(prediction, target))
        record["baselines"].append(baseline)
        for arm in ("random", "anti"):
            row = {"position": position}
            for kind in (
                "position_specific",
                "global_vector",
                "global_direction_position_rms",
            ):
                prediction = cached_array(
                    cache,
                    f"{model_name}_{arm}_{kind}_{position}",
                    lambda arm=arm, kind=kind, position=position, bare=bare: inject(
                        arm, kind, bare, position
                    ),
                )
                row[kind] = stats(nmse_rows(prediction, target))
            record["arms"][arm]["positions"].append(row)
        save()
        print(
            f"{model_name} A{position}: "
            + ", ".join(
                f"{arm} global="
                f"{record['arms'][arm]['positions'][-1]['global_direction_position_rms']['median']:.6f}"
                for arm in ("random", "anti")
            ),
            flush=True,
        )


def check_final_transfer(record: dict[str, object], expected: dict[str, float]) -> None:
    for arm, reference in expected.items():
        measured = record["arms"][arm]["positions"][-1]["position_specific"]["median"]
        error = abs(measured - reference)
        if error > 1e-4:
            raise RuntimeError(f"{arm} final transfer mismatch: {error}")
        record["arms"][arm]["final_position_specific_crosscheck"] = error


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/global_direction_generalization.json"),
    )
    args = parser.parse_args(argv)
    output = args.output.parent
    cache = output / "global_direction_cells"
    result: dict[str, object] = {
        "design": {
            "train_seeds": [91_000, 91_015],
            "eval_seeds": [92_000, 92_015],
            "positions": N_POSITIONS,
            "timesfm3_layer": 5,
            "timestral_layer": 3,
            "global_vector": "mean training offset over samples and positions",
            "global_direction_position_rms": (
                "pooled direction normalized to unit RMS, then multiplied by "
                "training position-specific RMS"
            ),
            "evaluation": (
                "official forecasts from truncated contexts; all 16 held-out "
                "samples and every observed-A count"
            ),
        },
        "timesfm3": {"layer": 5, "arms": {}},
        "timestral": {
            "layer": 3,
            "branches": {},
            "arms": {"random": {}, "anti": {}},
        },
    }

    def save() -> None:
        write_json(args.output, result)

    bare, random, target = random_prefix_cases(92_000, N_EVAL)
    inputs = {
        "bare": bare,
        "random": random,
        "anti": prefix_inputs(bare, "neg_first"),
    }
    timesfm_vectors = {}
    for arm in ("random", "anti"):
        train_bare = load_arrays(output / "offset_cells", "train_bare_16_residuals")[
            "data"
        ][5, :, :N_POSITIONS]
        eval_bare = load_arrays(output / "offset_cells", "eval_bare_16_residuals")[
            "data"
        ][5, :, :N_POSITIONS]
        train_prefix = load_arrays(
            output / "offset_cells", f"train_{arm}_16_residuals"
        )["data"][5, :, 1 : N_POSITIONS + 1]
        eval_prefix = load_arrays(output / "offset_cells", f"eval_{arm}_16_residuals")[
            "data"
        ][5, :, 1 : N_POSITIONS + 1]
        geometry, timesfm_vectors[arm] = geometry_record(
            train_prefix - train_bare, eval_prefix - eval_bare
        )
        result["timesfm3"]["arms"][arm] = {"geometry": geometry}

    timestral_vectors = {"plus": {}, "mirror": {}}
    for branch, name in enumerate(("plus", "mirror")):
        result["timestral"]["branches"][name] = {}
        train_bare = aligned_branch(
            load_arrays(output / "timestral_cells", "timestral_train_bare_residuals")[
                "data"
            ],
            branch,
            False,
        )[3]
        eval_bare = aligned_branch(
            load_arrays(output / "timestral_cells", "timestral_eval_bare_residuals")[
                "data"
            ],
            branch,
            False,
        )[3]
        for arm in ("random", "anti"):
            train_prefix = aligned_branch(
                load_arrays(
                    output / "timestral_cells", f"timestral_train_{arm}_residuals"
                )["data"],
                branch,
                True,
            )[3]
            eval_prefix = aligned_branch(
                load_arrays(
                    output / "timestral_cells", f"timestral_eval_{arm}_residuals"
                )["data"],
                branch,
                True,
            )[3]
            geometry, timestral_vectors[name][arm] = geometry_record(
                train_prefix - train_bare, eval_prefix - eval_bare
            )
            result["timestral"]["branches"][name][arm] = geometry
    save()

    print("loading TimesFM 3.0", flush=True)
    model = load_model("timesfm3")
    evaluate_positions(
        "timesfm3",
        result["timesfm3"],
        inputs,
        target,
        cache,
        lambda _arm, x: forecast("timesfm3", model, x, batch=N_EVAL),
        lambda arm, kind, x, position: (
            run_timesfm3(
                model,
                x,
                residual_add={5: timesfm_vectors[arm][kind][:position][None]},
                residual_region="context",
            ).prediction
        ),
        save,
    )
    previous = read_json(output / "remediation_offset.json")
    check_final_transfer(
        result["timesfm3"],
        {
            "random": previous["layers"][5]["common"]["median"],
            "anti": previous["anti_layers"][5]["common"]["median"],
        },
    )
    save()

    print("loading Timestral", flush=True)
    model = load_model("timestral")
    branch_vectors = {
        arm: {
            kind: np.stack(
                [timestral_vectors[name][arm][kind] for name in ("plus", "mirror")]
            )
            for kind in (
                "position_specific",
                "global_vector",
                "global_direction_position_rms",
            )
        }
        for arm in ("random", "anti")
    }
    evaluate_positions(
        "timestral",
        result["timestral"],
        inputs,
        target,
        cache,
        lambda _arm, x: forecast("timestral", model, x, batch=N_EVAL, horizon=PATCH),
        lambda arm, kind, x, position: run_timestral(
            model,
            x,
            residual_add={3: branch_vectors[arm][kind][:, :position][:, None]},
        )[0],
        save,
    )
    previous = read_json(output / "timestral_common_direction.json")
    check_final_transfer(
        result["timestral"],
        {
            "random": previous["layers"][3]["random"]["median"],
            "anti": previous["layers"][3]["anti"]["median"],
        },
    )
    save()
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
