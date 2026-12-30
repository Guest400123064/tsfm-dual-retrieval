import numpy as np

from retrieval.geometry import (
    cross_position_metrics,
    pooled_direction_offsets,
    trajectory_metrics,
)


def test_constant_states_have_no_position_or_step_geometry():
    metrics = trajectory_metrics(np.ones((3, 4, 8)))
    np.testing.assert_allclose(metrics["position_deviation"], 0)
    np.testing.assert_allclose(metrics["shared_step"], 0)
    np.testing.assert_allclose(metrics["shared_state"], 1)
    np.testing.assert_allclose(metrics["effective_rank"], 0)


def test_pooled_direction_preserves_position_magnitudes():
    offset = np.array([[1.0, 0.0], [0.0, 2.0]])
    vectors = pooled_direction_offsets(offset)
    assert vectors["global_vector"].flags.writeable
    np.testing.assert_allclose(vectors["global_vector"], [[0.5, 1.0], [0.5, 1.0]])
    position_rms = np.sqrt(np.mean(offset**2, axis=-1))
    np.testing.assert_allclose(
        np.sqrt(np.mean(vectors["global_direction_position_rms"] ** 2, axis=-1)),
        position_rms,
    )
    global_rms = np.sqrt(np.mean(vectors["global_vector"] ** 2, axis=-1))
    np.testing.assert_allclose(
        vectors["global_direction_position_rms"],
        vectors["global_vector"] * (position_rms / global_rms)[:, None],
    )


def test_cross_position_metrics_retain_full_geometry():
    offset = np.array([[[1.0, 0.0], [2.0, 0.0], [0.0, 3.0]]])
    metrics = cross_position_metrics(offset)
    np.testing.assert_allclose(
        metrics["offset_rms"], np.array([[1.0, 2.0, 3.0]]) / np.sqrt(2)
    )
    np.testing.assert_allclose(
        metrics["cosine"],
        [[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
    )
    np.testing.assert_allclose(metrics["adjacent_cosine"], [[1.0, 0.0]])
    np.testing.assert_allclose(metrics["mean_cosine_by_lag"], [[0.5, 0.0]])


def test_common_linear_trajectory_is_shared_and_one_dimensional():
    offsets = np.arange(4)[:, None, None]
    positions = np.arange(3)[None, :, None]
    direction = np.arange(1, 9)[None, None, :]
    metrics = trajectory_metrics((offsets + positions) * direction)
    np.testing.assert_allclose(metrics["shared_step"][1:], 1)
    np.testing.assert_allclose(metrics["step_coherence"][2:], 1)
    np.testing.assert_allclose(metrics["effective_rank"], 1)
