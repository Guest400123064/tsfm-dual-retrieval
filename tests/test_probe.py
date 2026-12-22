import numpy as np
import pytest

from retrieval import probe


def test_khat_exact_tone():
    y = np.sqrt(2.0) * np.cos(2 * np.pi * 7 * np.arange(32) / 32 + 0.3)
    assert probe.khat(y, y, 7.0) == pytest.approx(1.0 + 0.0j, abs=1e-12)


def test_khat_gain_and_phase():
    t = np.arange(32)
    y = np.cos(2 * np.pi * 3 * t / 32)
    shifted = 2 * np.cos(2 * np.pi * 3 * t / 32 + np.pi / 2)
    k = probe.khat(shifted, y, 3.0)
    assert abs(k) == pytest.approx(2.0, abs=1e-10)
    assert np.angle(k) == pytest.approx(np.pi / 2, abs=1e-10)


def test_ls_continuation_exact_single_and_two_tone():
    from retrieval import data

    phases = np.array([[0.3], [2.0]])
    x, y = data.pure_tone_contexts([7.25], phases.ravel(), context=160)
    np.testing.assert_allclose(probe.ls_continuation(x, [7.25]), y, atol=1e-8)

    phases2 = np.array([[0.3, 1.1], [2.0, 0.7]])
    x, y = data.multitone_contexts([2 + 1 / 3, 3 + 1 / 5], phases2, context=160)
    np.testing.assert_allclose(
        probe.ls_continuation(x, [2 + 1 / 3, 3 + 1 / 5]), y, atol=1e-6
    )
