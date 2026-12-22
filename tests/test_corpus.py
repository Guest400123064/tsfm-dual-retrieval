import numpy as np

from retrieval import corpus, data, motifs, probe


def test_sample_batch_shapes_and_determinism():
    a_x, a_y = corpus.sample_batch(np.random.default_rng(0), 8, notches=[(6.75, 7.5)])
    b_x, b_y = corpus.sample_batch(np.random.default_rng(0), 8, notches=[(6.75, 7.5)])
    assert a_x.shape == (8, 512)
    assert a_y.shape == (8, 32)
    assert np.array_equal(a_x, b_x)
    assert np.array_equal(a_y, b_y)


def test_cycle_rows_are_retrievable():
    x, y = corpus.sample_batch(np.random.default_rng(1), 8, weights=(0.0, 1.0, 0.0))
    for context, target in zip(x, y, strict=True):
        np.testing.assert_allclose(motifs.oracle_nn(context), target, atol=1e-6)


def test_tone_rows_respect_notch():
    x, _ = corpus.sample_batch(
        np.random.default_rng(2), 8, weights=(1.0, 0.0, 0.0), notches=[(4.0, 12.0)]
    )
    bands = data.band_grid()
    for row in x:
        residual = [_band_residual(row, b) for b in bands]
        best = bands[int(np.argmin(residual))]
        assert not 4.0 <= best <= 12.0


def _band_residual(row: np.ndarray, b: float) -> float:
    fit = probe.band_basis(len(row) - 32, b)
    coef, *_ = np.linalg.lstsq(fit, row[:-32], rcond=None)
    return float(((fit @ coef - row[:-32]) ** 2).mean())
