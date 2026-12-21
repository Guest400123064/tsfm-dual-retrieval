import numpy as np
import pytest

from retrieval import data


def test_band_grid_canonical():
    grid = data.band_grid()
    assert len(grid) == 60
    assert grid[0] == 0.25 and grid[-1] == 15.0
    assert sum(float(b).is_integer() for b in grid) == 15


def test_sample_bands_respects_notches():
    rng = np.random.default_rng(0)
    b = data.sample_bands(rng, 10_000, notches=[data.NOTCH7, data.NOTCH8])
    assert b.min() >= 0.25 and b.max() <= 15.5
    assert not data.in_notches(b, [data.NOTCH7]).any()
    assert not data.in_notches(b, [data.NOTCH8]).any()
    again = data.sample_bands(np.random.default_rng(0), 100, notches=[data.NOTCH7])
    first = data.sample_bands(np.random.default_rng(0), 100, notches=[data.NOTCH7])
    assert np.array_equal(first, again)


def test_sample_bands_rejects_covering_notch():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="cover"):
        data.sample_bands(rng, 10, notches=[(0.0, 16.0)])


def test_training_batch_shapes_and_noise_power():
    noise = 0.3
    noisy_x, noisy_y = data.training_batch(
        np.random.default_rng(1), 256, notches=[data.NOTCH7], noise_std=noise
    )
    clean_x, clean_y = data.training_batch(
        np.random.default_rng(1), 256, notches=[data.NOTCH7], noise_std=0.0
    )
    assert noisy_x.shape == clean_x.shape == (256, 512)
    assert noisy_y.shape == clean_y.shape == (256, 32)
    residual = np.concatenate([noisy_x - clean_x, noisy_y - clean_y], axis=1)
    assert residual.std() == pytest.approx(noise, rel=0.02)
    assert clean_x.std() == pytest.approx(1.0, rel=0.02)


def test_multitone_equals_sum_of_pure_tones():
    phases = data.phase_grid(4)
    xa, ya = data.pure_tone_contexts([3.0], phases)
    xb, yb = data.pure_tone_contexts([7.25], phases)
    x2, y2 = data.multitone_contexts([3.0, 7.25], np.stack([phases, phases], axis=1))
    np.testing.assert_allclose(x2, xa + xb, atol=1e-5)
    np.testing.assert_allclose(y2, ya + yb, atol=1e-5)
