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
