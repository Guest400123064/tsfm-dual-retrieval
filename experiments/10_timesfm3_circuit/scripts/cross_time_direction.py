"""Measure cross-position common-direction geometry from cached residuals."""

from __future__ import annotations

import argparse
from pathlib import Path

from timestral_common_direction import aligned_branch

from retrieval.checkpoint import load_arrays
from retrieval.geometry import cross_position_metrics
from retrieval.io import write_json


def serialized_metrics(offset):
    return {
        name: values.tolist() for name, values in cross_position_metrics(offset).items()
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cross_time_direction.json")
    )
    args = parser.parse_args(argv)
    cache = args.output.parent
    timesfm = {
        arm: load_arrays(cache / "offset_cells", f"train_{arm}_16_residuals")["data"]
        for arm in ("bare", "random", "anti")
    }
    timestral = {
        arm: load_arrays(cache / "timestral_cells", f"timestral_train_{arm}_residuals")[
            "data"
        ]
        for arm in ("bare", "random", "anti")
    }
    result = {
        "design": {
            "train_seeds": [91_000, 91_015],
            "positions": 16,
            "timesfm3_alignment": "prefix A1:A16 minus bare A1:A16",
            "timestral_alignment": (
                "plus and mirror branches separately; prefix A1:A16 minus bare A1:A16"
            ),
            "cosine": "between training-mean offsets at pairs of A positions",
            "rms": "root mean square over residual dimensions",
            "mean_cosine_by_lag": "lags 1 through 15",
        },
        "timesfm3": {},
        "timestral": {"plus": {}, "mirror": {}},
    }
    for arm in ("random", "anti"):
        delta = timesfm[arm][:, :, 1:17] - timesfm["bare"][:, :, :16]
        result["timesfm3"][arm] = serialized_metrics(delta.mean(axis=1))
        for branch, name in enumerate(("plus", "mirror")):
            delta = aligned_branch(timestral[arm], branch, True) - aligned_branch(
                timestral["bare"], branch, False
            )
            result["timestral"][name][arm] = serialized_metrics(delta.mean(axis=1))
    write_json(args.output, result)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
