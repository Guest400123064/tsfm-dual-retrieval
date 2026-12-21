"""Smoke test for Experiment 4's two-tone LCM generator.

Verifies the composite patch sequence repeats exactly every LCM(M1, M2)
patches (and at no smaller lag), that oracle_nn retrieval is exact at
L = LCM+1 and fails at L = LCM, then runs one forward pass per model at
L = 8 and L = LCM+1 (Pair A) so a broken backend fails here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import backends, data, motifs  # noqa: E402

PATCH = data.PATCH
PAIRS = {
    "pairA": {"bands": (2 + 1 / 3, 3 + 1 / 5), "periods": (3, 5)},
    "pairB": {"bands": (2 + 1 / 4, 3 + 1 / 5), "periods": (4, 5)},
}


def nmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(
        ((prediction - target) ** 2).mean(axis=1).sum() / (target**2).mean(axis=1).sum()
    )


def check_periodicity(name: str, bands: tuple[float, float], lcm: int) -> dict:
    phases = np.array([[0.3, 1.1], [2.0, 0.7]])
    x, _ = data.multitone_contexts(bands, phases, context=2 * lcm * PATCH)
    patches = x.reshape(len(phases), 2 * lcm, PATCH)
    exact = all(
        np.allclose(patches[:, t], patches[:, t + lcm], atol=1e-5) for t in range(lcm)
    )
    smaller = any(
        np.allclose(patches[:, :-lag], patches[:, lag:], atol=1e-5)
        for lag in range(1, lcm)
        if lcm % lag == 0
    )
    assert exact, f"{name}: composite not periodic at LCM={lcm}"
    assert not smaller, f"{name}: composite periodic at a smaller lag"
    return {"lcm": lcm, "periodic": exact, "no_smaller_period": not smaller}


def check_oracle(name: str, bands: tuple[float, float], lcm: int) -> dict:
    phases = np.array([[0.3, 1.1], [2.0, 0.7]])
    out = {}
    for length, expect_exact in ((lcm + 1, True), (lcm, False)):
        x, y = data.multitone_contexts(bands, phases, context=length * PATCH)
        error = nmse(np.stack([motifs.oracle_nn(c) for c in x]), y)
        if expect_exact:
            assert error < 1e-8, f"{name}: oracle not exact at L={length}"
        else:
            assert error > 0.1, f"{name}: oracle unexpectedly exact at L={length}"
        out[f"L{length}"] = error
    return out


def main() -> int:
    result = {}
    for name, spec in PAIRS.items():
        lcm = int(np.lcm(*spec["periods"]))
        result[name] = {
            "bands": list(spec["bands"]),
            **check_periodicity(name, spec["bands"], lcm),
            "oracle_nn": check_oracle(name, spec["bands"], lcm),
        }
        print(f"{name}: LCM={lcm}, periodicity and oracle checks pass")

    bands = PAIRS["pairA"]["bands"]
    lcm = result["pairA"]["lcm"]
    phases = np.array([[0.3, 1.1], [2.0, 0.7]])
    for length in (8, lcm + 1):
        x, y = data.multitone_contexts(bands, phases, context=length * PATCH)
        for name in ("timestral", "ciproto"):
            model = backends.load_model(name, x.shape[1], batch=16)
            prediction = backends.forecast(name, model, x, batch=16, horizon=PATCH)
            result["pairA"].setdefault("model_forward", {})[f"{name}_L{length}"] = nmse(
                prediction, y
            )
            print(f"pairA L={length} {name}: NMSE {nmse(prediction, y):.4f}")

    output = HERE.parent / "outputs/smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
