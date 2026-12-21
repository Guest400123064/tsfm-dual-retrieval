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
