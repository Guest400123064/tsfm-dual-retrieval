import numpy as np
import pytest

from retrieval.dither import (
    adjacent_patch_cosine,
    alternating_carrier,
    carrier_pattern,
    dither_forecast,
    gated_dither_forecast,
    gated_prefix_anchor_forecast,
    prefix_anchor_forecast,
)


def test_carrier_pattern_unit_rms():
    for kind in ("dc", "cos1", "rand"):
        pattern = carrier_pattern(kind, patch=32, seed=7)
        assert pattern.shape == (32,)
        assert float(np.sqrt(np.mean(pattern**2))) == pytest.approx(1.0, abs=1e-6)
        if kind != "dc":
            assert abs(float(pattern.mean())) < 1e-6


def test_alternating_carrier_parity_and_truncation():
    pattern = np.ones(4)
    context = alternating_carrier(12, pattern, start_patch=0)
    horizon = alternating_carrier(6, pattern, start_patch=3)
    np.testing.assert_array_equal(context, [1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1])
    np.testing.assert_array_equal(horizon, [-1, -1, -1, -1, 1, 1])


@pytest.mark.parametrize(
    ("n_ctx_patches", "horizon", "scale_by_std"),
    [(4, 32, False), (5, 40, True)],
)
def test_dither_forecast_exact_under_carrier_passthrough(
    n_ctx_patches, horizon, scale_by_std
):
    rng = np.random.default_rng(0)
    two_patch = rng.standard_normal((3, 64)) + 5.0
    total_patches = n_ctx_patches + (horizon + 31) // 32
    full = np.tile(two_patch, (1, (total_patches + 1) // 2))[:, : total_patches * 32]
    x = full[:, : n_ctx_patches * 32].astype(np.float32)
    y = full[:, n_ctx_patches * 32 : n_ctx_patches * 32 + horizon].astype(np.float32)

    def k2_oracle(arr: np.ndarray) -> np.ndarray:
        reps = (horizon + 63) // 64
        return np.tile(arr[:, -64:], (1, reps))[:, :horizon]

    out = dither_forecast(
        k2_oracle,
        x,
        eps=0.25,
        kind="dc",
        horizon=horizon,
        scale_by_std=scale_by_std,
    )
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, y, atol=1e-4)


def test_dither_forecast_constant_input_and_zero_eps():
    x = np.full((2, 64), 3.0, dtype=np.float32)

    def ignores_carrier(arr: np.ndarray) -> np.ndarray:
        return np.full((len(arr), 32), 3.0, dtype=np.float32)

    outputs = [
        dither_forecast(
            ignores_carrier,
            x,
            eps=0.2,
            kind="dc",
            scale_by_std=True,
            subtract_sign=sign,
        )
        for sign in (1.0, 0.0, -1.0)
    ]
    for output, expected in zip(outputs, (2.8, 3.0, 3.2), strict=True):
        np.testing.assert_allclose(output, expected, atol=1e-5)

    seen = []

    def last_patch(arr: np.ndarray) -> np.ndarray:
        seen.append(arr)
        return arr[:, -32:]

    out = dither_forecast(last_patch, x, eps=0.0)
    assert seen[0] is x
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, x[:, -32:])


def test_dither_forecast_per_row_patterns():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 64)).astype(np.float32)
    patterns = rng.standard_normal((3, 32))
    out = dither_forecast(
        lambda a: a[:, -64:-32], x, eps=0.2, patterns=patterns, scale_by_std=False
    )
    np.testing.assert_allclose(out, x[:, :32], atol=1e-5)


def test_gated_dither_triggers_only_on_aligned_rows():
    rng = np.random.default_rng(3)
    row_aligned = np.tile(rng.standard_normal(32), 4) + 100.0
    row_iid = rng.standard_normal(128) + 100.0
    x = np.stack([row_aligned, row_iid], axis=0).astype(np.float32)

    cosine = adjacent_patch_cosine(x, patch=32)
    assert cosine[0] == pytest.approx(1.0, abs=1e-6)
    assert abs(cosine[1]) < 0.4

    def k2_oracle(arr: np.ndarray) -> np.ndarray:
        return arr[:, -64:-32]

    out, triggered = gated_dither_forecast(k2_oracle, x, eps=0.3, threshold=0.85)
    np.testing.assert_array_equal(triggered, [True, False])
    np.testing.assert_array_equal(out[1], x[1, -64:-32])
    np.testing.assert_allclose(out[0], x[0, :32], atol=1e-4)


def test_gated_dither_rand_uses_distinct_per_row_patterns():
    rng = np.random.default_rng(5)
    base = np.tile(rng.standard_normal((1, 32)), (3, 4)).astype(np.float32)
    captured = []

    def capture_k2(arr: np.ndarray) -> np.ndarray:
        captured.append(arr.copy())
        return arr[:, -64:-32]

    out, triggered = gated_dither_forecast(
        capture_k2, base, eps=0.5, threshold=0.85, kind="rand", seed=7
    )
    assert triggered.all()
    first, second, third = (captured[0][i, :32] - base[i, :32] for i in range(3))
    assert not np.allclose(first, second)
    assert not np.allclose(second, third)
    np.testing.assert_allclose(out, base[:, :32], atol=1e-4)


def test_prefix_anchor_preserves_stats_and_antiphase():
    rng = np.random.default_rng(11)
    patch = rng.standard_normal((2, 32))
    patch -= patch.mean(axis=1, keepdims=True)
    x = (np.tile(patch, (1, 4)) + 7.5).astype(np.float32)
    seen = []

    def inspect(arr: np.ndarray) -> np.ndarray:
        seen.append(arr.copy())
        return arr[:, -32:]

    out = prefix_anchor_forecast(inspect, x, kind="neg_first", patch=32)
    augmented = seen[0]
    assert augmented.shape == (2, 5 * 32)
    np.testing.assert_array_equal(augmented[:, 32:], x)
    mean = x.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(augmented[:, :32] - mean, -(x[:, :32] - mean), atol=1e-5)
    np.testing.assert_array_equal(out, x[:, -32:])

    out_zero = prefix_anchor_forecast(inspect, x, kind="zero", patch=32)
    np.testing.assert_array_equal(seen[1][:, :32], 0.0)
    np.testing.assert_array_equal(out_zero, x[:, -32:])

    x_mix = np.concatenate(
        [x[:1], (rng.standard_normal((1, 128)) + 7.5).astype(np.float32)], axis=0
    )
    out_gated, triggered = gated_prefix_anchor_forecast(
        lambda a: a[:, -32:], x_mix, threshold=0.85, patch=32, horizon=32
    )
    np.testing.assert_array_equal(triggered, [True, False])
    np.testing.assert_array_equal(out_gated, x_mix[:, -32:])

    x_long = np.tile(patch[:1], (1, 64)).astype(np.float32)
    long_seen = []
    prefix_anchor_forecast(
        lambda a: (long_seen.append(a.shape[1]), a[:, -32:])[1],
        x_long,
        ratio=1 / 32,
        patch=32,
    )
    assert long_seen[0] == (64 + 2) * 32

    placebo_seen = []
    prefix_anchor_forecast(
        lambda a: (placebo_seen.append(a.copy()), a[:, -32:])[1],
        x_long,
        kind="position_placebo",
        ratio=1 / 32,
        patch=32,
    )
    placebo = placebo_seen[0]
    np.testing.assert_array_equal(placebo[:, :32], x_long[:, :32])
    np.testing.assert_allclose(
        placebo[:, 32:64] - x_long.mean(axis=1, keepdims=True),
        -(x_long[:, :32] - x_long.mean(axis=1, keepdims=True)),
        atol=1e-5,
    )
    np.testing.assert_array_equal(placebo[:, 64:], x_long)
