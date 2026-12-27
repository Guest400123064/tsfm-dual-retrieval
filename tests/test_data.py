import numpy as np

from retrieval import data


def test_copy_band_repeats_last_patch():
    x, y = data.pure_tone_contexts([7.0], data.phase_grid(4), context=128, horizon=32)
    patches = x.reshape(4, 4, 32)
    for row in patches:
        assert np.allclose(row, row[0], atol=1e-6)
    assert np.allclose(y, patches[:, 0], atol=1e-6)


def test_natural_continuation_matches_full_tone():
    bands = [0.25, 7.25]
    phases = data.phase_grid(4)
    context, horizon = 128, 32
    x, y = data.pure_tone_contexts(bands, phases, context=context, horizon=horizon)
    u = np.arange(context + horizon)
    for i, b in enumerate(bands):
        full = np.sqrt(2.0) * np.cos(2 * np.pi * b * u / 32 + phases[:, None])
        rows = slice(i * len(phases), (i + 1) * len(phases))
        np.testing.assert_allclose(x[rows], full[:, :context], atol=1e-6)
        np.testing.assert_allclose(y[rows], full[:, context:], atol=1e-6)


def test_multitone_composite_patch_period_is_lcm():
    bands = [2 + 1 / 3, 3 + 1 / 5]
    phases = np.array([[0.3, 1.1]])
    x, _ = data.multitone_contexts(bands, phases, context=32 * 30)
    patches = x.reshape(1, 30, 32)
    for t in range(15):
        assert np.allclose(patches[:, t], patches[:, t + 15], atol=1e-5)
    for lag in (1, 3, 5):
        assert not np.allclose(patches[:, :-lag], patches[:, lag:], atol=1e-5)


def test_band_grid_and_multitone_composition():
    grid = data.band_grid()
    assert len(grid) == 60
    assert grid[0] == 0.25 and grid[-1] == 15.0
    assert sum(float(band).is_integer() for band in grid) == 15

    phases = data.phase_grid(4)
    xa, ya = data.pure_tone_contexts([3.0], phases)
    xb, yb = data.pure_tone_contexts([7.25], phases)
    x2, y2 = data.multitone_contexts([3.0, 7.25], np.stack([phases, phases], axis=1))
    np.testing.assert_allclose(x2, xa + xb, atol=1e-5)
    np.testing.assert_allclose(y2, ya + yb, atol=1e-5)
