import numpy as np

from retrieval.readout import split_readout


def test_readout_split_recovers_row_and_null_spaces():
    result = split_readout(
        np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([1.0, 2.0, 3.0]),
    )
    np.testing.assert_allclose(result["visible"], [1.0, 2.0, 0.0])
    np.testing.assert_allclose(result["null"], [0.0, 0.0, 3.0])
    assert result["rank"] == 2


def test_zero_readout_has_only_null_component():
    result = split_readout(np.zeros((2, 3)), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result["visible"], 0)
    np.testing.assert_allclose(result["null"], [1.0, 2.0, 3.0])
    assert result["rank"] == 0
