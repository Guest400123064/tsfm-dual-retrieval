import numpy as np

from retrieval import checkpoint


def test_cached_array_computes_once(tmp_path):
    calls = []
    data = np.arange(5.0)

    def compute():
        calls.append(1)
        return data

    first = checkpoint.cached_array(tmp_path, "cell", compute)
    second = checkpoint.cached_array(tmp_path, "cell", compute)
    assert calls == [1]
    np.testing.assert_array_equal(first, data)
    np.testing.assert_array_equal(second, data)
    assert not (tmp_path / ".cell.tmp").exists()


def test_cached_array_separate_names(tmp_path):
    checkpoint.cached_array(tmp_path, "a", lambda: np.ones(2))
    checkpoint.cached_array(tmp_path, "b", lambda: np.zeros(2))
    np.testing.assert_array_equal(
        checkpoint.cached_array(tmp_path, "a", lambda: np.full(2, 9.0)),
        np.ones(2),
    )
