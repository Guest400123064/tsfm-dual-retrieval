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


@pytest.mark.parametrize("kind", ["dc", "cos1", "rand"])
def test_carrier_pattern_unit_rms(kind):
    p = carrier_pattern(kind, patch=32, seed=7)
    assert p.shape == (32,)
    assert float(np.sqrt(np.mean(p**2))) == pytest.approx(1.0, abs=1e-6)
    if kind != "dc":
        assert abs(float(p.mean())) < 1e-6


def test_carrier_pattern_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown carrier"):
        carrier_pattern("chirp")


def test_alternating_carrier_parity_and_truncation():
    p = np.ones(4)
    ctx = alternating_carrier(12, p, start_patch=0)
    hor = alternating_carrier(6, p, start_patch=3)
    np.testing.assert_array_equal(ctx, [1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1])
    np.testing.assert_array_equal(hor, [-1, -1, -1, -1, 1, 1])


@pytest.mark.parametrize("n_ctx_patches", [4, 5])
@pytest.mark.parametrize("horizon", [32, 40, 64])
@pytest.mark.parametrize("scale_by_std", [False, True])
def test_dither_forecast_exact_under_carrier_passthrough(
    n_ctx_patches, horizon, scale_by_std
):
    # True 2-patch periodic base [A, B, A, B, ...] with non-zero mean offset.
    rng = np.random.default_rng(0)
    two_patch = rng.standard_normal((3, 64)) + 5.0
    total_patches = n_ctx_patches + (horizon + 31) // 32
    full = np.tile(two_patch, (1, (total_patches + 1) // 2))[:, : total_patches * 32]
    x = full[:, : n_ctx_patches * 32].astype(np.float32)
    y = full[:, n_ctx_patches * 32 : n_ctx_patches * 32 + horizon].astype(np.float32)

    # Ideal K=2 oracle: copies the matching-parity 2-patch suffix forward.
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


def test_dither_forecast_constant_input_and_ablations():
    x = np.full((2, 64), 3.0, dtype=np.float32)

    # Predictor that ignores the carrier exposes the pass-through assumption.
    def ignores_carrier(arr: np.ndarray) -> np.ndarray:
        return np.full((len(arr), 32), 3.0, dtype=np.float32)

    out_sub = dither_forecast(
        ignores_carrier, x, eps=0.2, kind="dc", scale_by_std=True, subtract_sign=1.0
    )
    out_nosub = dither_forecast(
        ignores_carrier, x, eps=0.2, kind="dc", scale_by_std=True, subtract_sign=0.0
    )
    out_wrong = dither_forecast(
        ignores_carrier, x, eps=0.2, kind="dc", scale_by_std=True, subtract_sign=-1.0
    )
    np.testing.assert_allclose(out_sub, 2.8, atol=1e-5)
    np.testing.assert_allclose(out_nosub, 3.0, atol=1e-5)
    np.testing.assert_allclose(out_wrong, 3.2, atol=1e-5)


def test_dither_forecast_per_row_patterns_and_validation():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 64)).astype(np.float32)
    pats = rng.standard_normal((3, 32))
    out = dither_forecast(
        lambda a: a[:, -64:-32], x, eps=0.2, patterns=pats, scale_by_std=False
    )
    np.testing.assert_allclose(out, x[:, :32], atol=1e-5)

    with pytest.raises(ValueError, match="multiple of patch"):
        dither_forecast(lambda a: a[:, :32], np.ones((2, 50)), eps=0.1)
    with pytest.raises(ValueError, match="patterns must have shape"):
        dither_forecast(lambda a: a[:, :32], x, eps=0.1, patterns=np.ones((2, 32)))


def test_dither_forecast_zero_eps_passthrough():
    seen = []

    def fn(arr: np.ndarray) -> np.ndarray:
        seen.append(arr)
        return arr[:, -32:]

    x = np.ones((2, 64), dtype=np.float32)
    out = dither_forecast(fn, x, eps=0.0)
    assert seen[0] is x
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, x[:, -32:])


def test_gated_dither_triggers_only_on_aligned_rows():
    rng = np.random.default_rng(3)
    # Row 0: exact K=1 repeat + large DC offset (must still trigger).
    row_aligned = np.tile(rng.standard_normal(32), 4) + 100.0
    # Row 1: iid noise + large DC offset (must NOT trigger).
    row_iid = rng.standard_normal(128) + 100.0
    x = np.stack([row_aligned, row_iid], axis=0).astype(np.float32)

    cos = adjacent_patch_cosine(x, patch=32)
    assert cos[0] == pytest.approx(1.0, abs=1e-6)
    assert abs(cos[1]) < 0.4

    seen_calls = []

    def k2_oracle(arr: np.ndarray) -> np.ndarray:
        seen_calls.append(arr.copy())
        return arr[:, -64:-32]

    out, triggered = gated_dither_forecast(k2_oracle, x, eps=0.3, threshold=0.85)
    np.testing.assert_array_equal(triggered, [True, False])
    # Untriggered row passed unmodified; triggered row recovered via exact inverse.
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
    # All 3 identical rows must receive distinct injected random carriers.
    d0 = captured[0][0, :32] - base[0, :32]
    d1 = captured[0][1, :32] - base[1, :32]
    d2 = captured[0][2, :32] - base[2, :32]
    assert not np.allclose(d0, d1)
    assert not np.allclose(d1, d2)
    np.testing.assert_allclose(out, base[:, :32], atol=1e-4)


def test_prefix_anchor_preserves_stats_and_antiphase():
    rng = np.random.default_rng(11)
    p = rng.standard_normal((2, 32))
    p = p - p.mean(axis=1, keepdims=True)
    x = (np.tile(p, (1, 4)) + 7.5).astype(np.float32)

    seen = []

    def inspect_fn(arr: np.ndarray) -> np.ndarray:
        seen.append(arr.copy())
        return arr[:, -32:]

    out = prefix_anchor_forecast(inspect_fn, x, kind="neg_first", patch=32)
    aug = seen[0]
    assert aug.shape == (2, 5 * 32)
    # Real context patches are untouched.
    np.testing.assert_array_equal(aug[:, 32:], x)
    # Centered prefix is exact negation of centered first patch (cos = -1).
    mu = x.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(aug[:, :32] - mu, -(x[:, :32] - mu), atol=1e-5)
    np.testing.assert_array_equal(out, x[:, -32:])

    # Zero prefix control and gated passthrough.
    out_z = prefix_anchor_forecast(inspect_fn, x, kind="zero", patch=32)
    np.testing.assert_array_equal(seen[1][:, :32], 0.0)
    np.testing.assert_array_equal(out_z, x[:, -32:])

    x_mix = np.concatenate(
        [x[:1], (rng.standard_normal((1, 128)) + 7.5).astype(np.float32)], axis=0
    )
    out_g, trig = gated_prefix_anchor_forecast(
        lambda a: a[:, -32:], x_mix, threshold=0.85, patch=32, horizon=32
    )
    np.testing.assert_array_equal(trig, [True, False])
    np.testing.assert_array_equal(out_g, x_mix[:, -32:])

    # Proportional prefix ratio: L=64 with ratio=1/32 -> m=2 prepended patches.
    x_long = np.tile(p[:1], (1, 64)).astype(np.float32)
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
