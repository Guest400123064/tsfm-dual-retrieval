import numpy as np
import pytest

from retrieval import motifs


def test_motif_normalization():
    rng = np.random.default_rng(0)
    for kind in motifs.CONSTRUCTIONS:
        m = motifs.motif(kind, rng)
        assert abs(m.mean()) < 1e-10
        assert np.sqrt((m**2).mean()) == pytest.approx(1.0, abs=1e-12)


def test_cycle_sequence_layout():
    context, target = motifs.cycle_sequence("white", k=4, seed=7)
    patches = context.reshape(3, 4, 32)
    assert np.array_equal(patches[0], patches[1])
    assert np.array_equal(patches[1], patches[2])
    assert np.array_equal(patches[-1, 0], target)


def test_oracle_exact_on_cycles():
    for kind in motifs.CONSTRUCTIONS:
        for k in (1, 2, 4, 8):
            context, target = motifs.cycle_sequence(kind, k=k, seed=13)
            np.testing.assert_allclose(motifs.oracle_nn(context), target, atol=1e-6)


def test_persistence_exact_only_at_k1():
    context, target = motifs.cycle_sequence("smooth", k=1, seed=3)
    np.testing.assert_allclose(motifs.persistence(context), target, atol=1e-6)
    context, target = motifs.cycle_sequence("smooth", k=2, seed=3)
    assert not np.allclose(motifs.persistence(context), target, atol=1e-3)


def test_walk_is_detrended():
    rng = np.random.default_rng(1)
    t = np.arange(32, dtype=float)
    t = t - t.mean()
    for _ in range(20):
        m = motifs.motif("walk", rng)
        assert abs(m @ t) / (t @ t) < 1e-10


def test_sequence_seed_stable():
    _, a = motifs.cycle_sequence("white", k=2, seed=motifs.sequence_seed("white", 2, 5))
    _, b = motifs.cycle_sequence("white", k=2, seed=motifs.sequence_seed("white", 2, 5))
    assert np.array_equal(a, b)


def test_partial_cycle_layout_and_pairing():
    context, target = motifs.partial_cycle(4, seed=11, length=7)
    patches = context.reshape(7, 32)
    assert np.array_equal(patches[0], patches[4])
    assert np.array_equal(patches[2], patches[6])
    np.testing.assert_allclose(target, patches[3])
    other, _ = motifs.partial_cycle(4, seed=11, length=5)
    assert np.array_equal(context[: 5 * 32], other)
