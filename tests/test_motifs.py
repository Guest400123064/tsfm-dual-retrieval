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


def test_recursive_seasonal_naive():
    context = np.arange(6.0)
    np.testing.assert_array_equal(
        motifs.seasonal_naive(context, lag=4, horizon=8),
        [2, 3, 4, 5, 2, 3, 4, 5],
    )
    with pytest.raises(ValueError, match="require"):
        motifs.seasonal_naive(context, lag=0, horizon=4)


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


def test_induction_battery_layout_and_matched_pairs():
    battery = motifs.induction_battery(16, primary=2, secondary=12, seed=7)
    base, target = battery["induction"]
    query, query_target = battery["query_swap"]
    successor, successor_target = battery["successor_swap"]
    patches = base.reshape(16, 32)
    np.testing.assert_array_equal(patches[-1], patches[2])
    np.testing.assert_array_equal(target, patches[3])
    assert len(np.unique(patches, axis=0)) == 15

    np.testing.assert_array_equal(query[:-32], base[:-32])
    np.testing.assert_array_equal(query[-32:], patches[12])
    np.testing.assert_array_equal(query_target, patches[13])

    successor_patches = successor.reshape(16, 32)
    changed = np.any(successor_patches != patches, axis=1)
    np.testing.assert_array_equal(changed, np.arange(16) == 3)
    np.testing.assert_array_equal(successor_target, successor_patches[3])
    for context, expected in battery.values():
        np.testing.assert_allclose(motifs.oracle_nn(context), expected, atol=1e-6)


def test_supported_induction_has_consistent_transitions_and_matched_swap():
    battery = motifs.supported_induction_battery(16, primary=2, secondary=12, seed=7)
    context, target = battery["supported"]
    successor, successor_target = battery["supported_successor_swap"]
    patches = context.reshape(16, 32)
    successor_patches = successor.reshape(16, 32)

    np.testing.assert_array_equal(patches[12:14], patches[2:4])
    np.testing.assert_array_equal(patches[-1], patches[2])
    np.testing.assert_array_equal(target, patches[3])
    changed = np.any(successor_patches != patches, axis=1)
    np.testing.assert_array_equal(changed, np.isin(np.arange(16), [3, 13]))
    np.testing.assert_array_equal(successor_patches[3], successor_target)
    np.testing.assert_array_equal(successor_patches[13], successor_target)
    for context, expected in battery.values():
        np.testing.assert_allclose(motifs.oracle_nn(context), expected, atol=1e-6)

    contexts, targets = [], []
    for primary in (0, 8, 13):
        for secondary in range(0, 14, 2):
            if len({primary, primary + 1, secondary, secondary + 1}) < 4:
                continue
            context, target = motifs.supported_induction_battery(
                16, primary, secondary, seed=11
            )["supported"]
            contexts.append(context)
            targets.append(target)
    contexts, targets = np.stack(contexts), np.stack(targets)
    patches = contexts.reshape(len(contexts), 16, 32)
    for index in range(16):
        for prediction in (patches[:, index], patches[:, -index - 1]):
            error = ((prediction - targets) ** 2).mean(axis=1)
            assert np.median(error) > 0.1


def test_induction_battery_has_no_fixed_position_or_lag_solution():
    batteries = [
        motifs.induction_battery(16, primary=position, secondary=12, seed=11)
        for position in (0, 8)
    ]
    contexts = np.stack([battery["induction"][0] for battery in batteries])
    targets = np.stack([battery["induction"][1] for battery in batteries])
    patches = contexts.reshape(2, 16, 32)
    for index in range(16):
        for prediction in (patches[:, index], patches[:, -index - 1]):
            error = ((prediction - targets) ** 2).mean(axis=1)
            assert error.max() > 0.1


def test_induction_position_lag_controls():
    early_targets = []
    for length in (6, 8, 10, 12, 14, 16):
        context, target = motifs.induction_battery(length, 0, 2, seed=5)["induction"]
        patches = context.reshape(length, 32)
        np.testing.assert_array_equal(patches[-1], patches[0])
        early_targets.append(target)
    for target in early_targets[1:]:
        np.testing.assert_array_equal(target, early_targets[0])

    for position in (0, 2, 4, 6, 8):
        length = position + 8
        secondary = 2 if position == 0 else 0
        context, target = motifs.induction_battery(length, position, secondary, seed=5)[
            "induction"
        ]
        patches = context.reshape(length, 32)
        np.testing.assert_array_equal(patches[-1], patches[position])
        np.testing.assert_array_equal(target, patches[position + 1])


def test_induction_battery_rejects_overlapping_bigrams():
    with pytest.raises(ValueError, match="must not overlap"):
        motifs.induction_battery(16, primary=0, secondary=1, seed=0)
    with pytest.raises(ValueError, match="must fit"):
        motifs.induction_battery(16, primary=14, secondary=0, seed=0)
