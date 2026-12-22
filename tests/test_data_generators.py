import numpy as np

from retrieval import data


def test_band_grid_canonical():
    grid = data.band_grid()
    assert len(grid) == 60
    assert grid[0] == 0.25 and grid[-1] == 15.0
    assert sum(float(b).is_integer() for b in grid) == 15


def test_multitone_equals_sum_of_pure_tones():
    phases = data.phase_grid(4)
    xa, ya = data.pure_tone_contexts([3.0], phases)
    xb, yb = data.pure_tone_contexts([7.25], phases)
    x2, y2 = data.multitone_contexts([3.0, 7.25], np.stack([phases, phases], axis=1))
    np.testing.assert_allclose(x2, xa + xb, atol=1e-5)
    np.testing.assert_allclose(y2, ya + yb, atol=1e-5)
